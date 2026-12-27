"""Compare finite segments in Godot's physics world and exported simulation scenes.

This is an optional geometric test. A detached export itself launches no ray probes.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np

from grec.clearance import envelope
from grec.convert import bounds as collider_bounds
from grec.scene import write_json
from grec.verification import verified_input

ROOT = Path(__file__).resolve().parents[1]


def segments(endpoints):
    rays = np.asarray(endpoints, float)
    if (
        rays.ndim != 3
        or rays.shape[1:] != (2, 3)
        or not 0 < len(rays) <= 100000
        or not np.isfinite(rays).all()
    ):
        raise ValueError("Expected 1 to 100000 pairs of finite 3D points")
    delta = rays[:, 1] - rays[:, 0]
    length = np.linalg.norm(delta, axis=1)
    if not np.isfinite(length).all() or min(length) < 1e-5:
        raise ValueError("Invalid segment length")
    return [(p, d / size, float(size)) for p, d, size in zip(rays[:, 0], delta, length)]


def region_rays(box, count, seed):
    """Shoot from box faces to opposite faces. Half vertical, half horizontal."""
    lo, hi = np.asarray(box, float).reshape(2, 3)
    if (hi <= lo).any() or not np.isfinite(box).all() or not 1 <= count <= 100000:
        raise ValueError("Invalid bounds or count")
    start = np.random.default_rng(seed).uniform(lo, hi, size=(count, 3))
    end = start.copy()
    for i, axis in enumerate([2, 0, 2, 1]):
        a, b = (lo[axis], hi[axis]) if i == 1 else (hi[axis], lo[axis])
        start[i::4, axis] = a
        end[i::4, axis] = b
    return np.stack([start, end], axis=1)


def mujoco_hits(model, lines):
    names = {
        g["id"]: g["path"] for g in json.loads((model / "shapes.json").read_text())
    }
    m = mj.MjModel.from_xml_path(str(model / "scene.xml"))
    data = mj.MjData(m)
    mj.mj_forward(m, data)
    index = np.empty(1, np.int32)
    result = []
    for p, d, limit in lines:
        distance = mj.mj_ray(m, data, p, d, None, 1, -1, index)
        if 0 <= distance <= limit:
            result.append([float(distance), names[m.geom(index[0]).name]])
        else:
            result.append([-1.0, ""])
    return result


def compare(reference, results, tolerance_m):
    if not len(reference) or len(results) != len(reference):
        raise ValueError("Incomplete set of hits")
    distances = np.array(
        [[row[0] for row in hits] for hits in (reference, results)], float
    )
    if not np.isfinite(distances).all() or ((distances < 0) & (distances != -1)).any():
        raise ValueError("Invalid hit distance")
    a, b = distances
    both = (a >= 0) & (b >= 0)
    extra = (a < 0) & (b >= 0)
    missing = (a >= 0) & (b < 0)
    difference = abs(a - b)
    offset = both & (difference > tolerance_m)
    bad = extra | missing | offset
    return dict(
        n=len(a),
        reference_hits=int((a >= 0).sum()),
        hits=int((b >= 0).sum()),
        both_hit=int(both.sum()),
        both_miss=int(((a < 0) & (b < 0)).sum()),
        extra_hits=int(extra.sum()),
        missing_hits=int(missing.sum()),
        displaced=int(offset.sum()),
        disagreements=int(bad.sum()),
        p95_abs_mm=float(np.percentile(difference[both], 95) * 1000)
        if both.any()
        else None,
        max_abs_mm=float(difference[both].max() * 1000) if both.any() else None,
        first_disagreements=np.flatnonzero(bad)[:20].tolist(),
    )


def classify_starts(rays, shapes):
    """Diagnose origins on or inside exported proxies, never remove a ray."""
    origins = np.asarray(rays)[:, 0, :]
    mask, _ = envelope(*origins.T, shapes, low=0.0, high=0.0)
    for g in shapes:
        if g["kind"] == "hfield":
            lo, hi = collider_bounds(g)
            mask |= np.all((origins >= lo) & (origins <= hi), axis=1)
    return mask


def start_breakdown(starts, pairs, tolerance):
    counts = {}
    for key, (reference, measured) in pairs.items():
        a, b = (np.array([h[0] for h in hits]) for hits in (reference, measured))
        mismatch = ((a < 0) != (b < 0)) | (
            (a >= 0) & (b >= 0) & (abs(a - b) > tolerance)
        )
        counts[key] = dict(
            flagged_start_disagreements=int((mismatch & starts).sum()),
            other_start_disagreements=int((mismatch & ~starts).sum()),
        )
    return dict(
        scope="Possible overlap with an exported shape at the start. Conservative bounds for heightfields, capsules and tilted cylinders. All rays remain in the primary counts.",
        flagged=int(starts.sum()),
        other=int((~starts).sum()),
        comparisons=counts,
    )


def source_face_breakdown(meshes, rays, pairs, tolerance, out):
    """Identify coincident reversed surfaces without changing the query outcome."""
    from grec.source_mesh import surface_hits

    front, back = surface_hits(meshes, rays)
    reverse_first = np.isfinite(back) & (back + 1e-6 < front)
    np.savez_compressed(out / "source_faces.npz", front_m=front, back_m=back)
    details = {}
    for key, (a, b) in pairs.items():
        if not key.startswith("godot_to_"):
            continue
        ref = np.asarray([d for d, _ in a])
        target = np.asarray([d for d, _ in b])
        extra = (ref < 0) & (target >= 0)
        moved = (ref >= 0) & (target >= 0) & (abs(ref - target) > tolerance)
        nearest = reverse_first & (extra | moved)
        match = nearest & (abs(target - back) <= tolerance)
        details[key] = dict(
            reverse_first_on_disagreement=int(nearest.sum()),
            distance_matches_back=int(match.sum()),
            examples=np.flatnonzero(match)[:20].tolist(),
        )
    return dict(
        scope="Distances to source concave triangles only. A matching back surface is a diagnostic, not proof of contact or a reason to discard a query.",
        reverse_first=int(reverse_first.sum()),
        comparisons=details,
    )


def run(args):
    model = args.model.resolve()
    project = args.project.resolve()
    out = args.out.resolve()
    hashes = verified_input(model)
    report = json.loads((model / "report.json").read_text())
    scene = report.get("source", "")
    if (
        not scene.startswith("res://")
        or not (project / scene[6:]).resolve().is_relative_to(project)
        or not (project / scene[6:]).is_file()
    ):
        raise ValueError(
            "Supply the trusted, imported project used to produce this snapshot"
        )
    if not (project / "project.godot").is_file() or not (project / ".godot").is_dir():
        raise ValueError("Import the trusted Godot project first")
    if args.frames < 0 or not np.isfinite(args.tolerance_mm) or args.tolerance_mm < 0:
        raise ValueError("Invalid frame count or tolerance")
    layer = int(report.get("layer", 1))
    rays = (
        np.asarray(json.loads(args.queries.read_text()), float)
        if args.queries
        else region_rays(args.bounds, args.count, args.seed)
    )
    lines = segments(rays)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "rays.json", rays)
    write_json(out / "godot_queries.json", [[a, b, layer] for a, b in rays])
    with (out / "godot.log").open("w") as log:
        subprocess.run(
            [
                ROOT / "scripts/godot.sh",
                "--path",
                project,
                "--script",
                ROOT / "grec/ray_probe.gd",
                "--",
                scene,
                out / "godot_queries.json",
                out / "godot.json",
                str(args.frames),
                out / "godot_inside.json",
                report.get("freeze_bodies") or "",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=240,
        )
    ref = json.loads((out / "godot.json").read_text())
    inside = json.loads((out / "godot_inside.json").read_text())
    if len(ref) != len(lines) or len(inside) != len(lines):
        raise ValueError("Incomplete Godot reference")
    mj_hits = mujoco_hits(model, lines)
    write_json(out / "mujoco.json", mj_hits)
    tolerance = args.tolerance_mm / 1000
    pairs = {"godot_to_mujoco": (ref, mj_hits)}
    if args.isaac_python:
        write_json(out / "segments.json", lines)
        env = {
            key: v
            for key, v in os.environ.items()
            if key not in ("PYTHONPATH", "VIRTUAL_ENV")
        }
        env["PYTHONNOUSERSITE"] = "1"
        with (out / "isaac.log").open("w") as log:
            subprocess.run(
                [
                    args.isaac_python.resolve(),
                    "-m",
                    "research.isaac_static",
                    model,
                    out / "segments.json",
                    out / "isaac.json",
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
        isaac = json.loads((out / "isaac.json").read_text())
        pairs.update(godot_to_isaac=(ref, isaac), mujoco_to_isaac=(mj_hits, isaac))
    comparisons = {key: compare(a, b, tolerance) for key, (a, b) in pairs.items()}
    starts = classify_starts(rays, json.loads((model / "shapes.json").read_text()))
    write_json(out / "flagged_starts.json", np.flatnonzero(starts))
    if verified_input(model) != hashes:
        raise ValueError("The model changed during the test")
    log = (out / "godot.log").read_text(errors="replace")
    errors = [line for line in log.splitlines() if "ERROR:" in line]
    scale_adjustments = report.get("jolt_scale_adjustments")
    matched_scales = 0
    if scale_adjustments:
        from grec.jolt import validate_scale_messages

        matched_scales = validate_scale_messages(errors, scale_adjustments)
    review = bool(errors) or any(
        not result["both_hit"] or result["disagreements"]
        for result in comparisons.values()
    )
    result = dict(
        schema="grec.ray_check/1",
        status="review" if review else "matched",
        source=scene,
        layer=layer,
        frames=args.frames,
        freeze_bodies=report.get("freeze_bodies"),
        model_sha256=hashes,
        tolerance_mm=args.tolerance_mm,
        godot_errors=errors,
        verified_jolt_scale_messages=matched_scales,
        scope="First-hit distances on sampled segments only. Inspect logs, starting overlaps and ROI edges.",
        comparisons=comparisons,
        hit_from_inside={
            "scope": "Second Godot query on the same physics frame with hit_from_inside=true. The primary comparisons keep false and all samples.",
            "zero_distance_hits": sum(d == 0 for d, _ in inside),
            "godot_change": compare(ref, inside, tolerance),
            "comparisons": {
                key: compare(inside, b, tolerance)
                for key, (_, b) in pairs.items()
                if key.startswith("godot_to_")
            },
        },
        start_breakdown=start_breakdown(starts, pairs, tolerance),
    )
    sidecar = model / "usd_meshes.json"
    if sidecar.is_file():
        result["source_faces"] = source_face_breakdown(
            json.loads(sidecar.read_text()), rays, pairs, tolerance, out
        )
    write_json(out / "summary.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--project",
        type=Path,
        required=True,
        help="Trusted imported source project. May execute code.",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=0,
        help="Opt into running the original scene for a procedural test.",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--queries",
        type=Path,
        help="JSON array of [[x0,y0,z0],[x1,y1,z1]] endpoints, metres Z up",
    )
    source.add_argument(
        "--bounds", type=float, nargs=6, help="x0 y0 z0 x1 y1 z1 for seeded probes"
    )
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument("--tolerance-mm", type=float, default=10.0)
    p.add_argument(
        "--isaac-python",
        type=Path,
        help="Optional interpreter or wrapper for Isaac Sim 5.1",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    try:
        result = run(args)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        p.error(str(exc))
    print("GREC_RAYS", result["status"], args.out)
    for name, stats in result["comparisons"].items():
        print(name, stats["disagreements"], "/", stats["n"], "disagree")


if __name__ == "__main__":
    main()
