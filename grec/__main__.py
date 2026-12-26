"""Export a trusted, imported Godot 4 scene to static MJCF and USD with an audit trail."""

from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time
import numpy as np
from .scene import Snapshot, write_json
from .convert import export, convert
from .primitives import proposed
from .audit import audit

ROOT = Path(__file__).resolve().parents[1]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--project",
        type=Path,
        help="Path to an imported project (may execute project scripts)",
    )
    src.add_argument(
        "--snapshot",
        type=Path,
        help="Reuse a GREC snapshot containing scene.json and buffers.bin",
    )
    p.add_argument("--scene", help="res://... file for --project")
    p.add_argument(
        "--frames",
        type=int,
        default=0,
        help="Opt into runtime generation for this many physics frames",
    )
    p.add_argument("--out", type=Path, required=True, help="New or empty output folder")
    p.add_argument(
        "--mode",
        choices=["components", "hull", "coacd", "primitive-repair", "single-floor"],
        default="components",
    )
    p.add_argument("--layer", type=int, default=1, help="Godot collision bitmask")
    p.add_argument(
        "--roi", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1")
    )
    p.add_argument(
        "--visuals",
        action="store_true",
        help="Export static meshes and supported albedo textures",
    )
    p.add_argument("--visual-roi", type=float, nargs=6, help="Override visual crop box")
    p.add_argument(
        "--xy-bounds",
        type=float,
        nargs=4,
        help="Limit the single-floor search, metres, Z up",
    )
    routes = p.add_mutually_exclusive_group()
    routes.add_argument(
        "--route",
        nargs=5,
        type=float,
        metavar=("X", "Y", "Z", "YAW_DEG", "LENGTH_M"),
        help="Check a straight, level route",
    )
    routes.add_argument(
        "--suggest-route",
        action="store_true",
        help="Test the automatic single-floor suggestion on the chosen physical model",
    )
    return p


def main():
    p = parser()
    a = p.parse_args()
    if a.project:
        if (
            not (a.project / "project.godot").is_file()
            or not (a.project / ".godot").is_dir()
        ):
            p.error("Import a trusted Godot project first. See README.md.")
        if (
            not a.scene
            or not a.scene.startswith("res://")
            or ".." in Path(a.scene[6:]).parts
            or not (a.project / a.scene[6:]).is_file()
        ):
            p.error("Provide --scene res://path/scene.tscn within this project")
    elif a.frames or a.scene or a.visuals:
        p.error("--frames, --scene and --visuals need --project")
    if a.layer <= 0 or a.layer > 2**32 - 1 or a.frames < 0:
        p.error("Expected a positive layer mask and non-negative frame count")
    if a.visual_roi and not a.visuals:
        p.error("--visual-roi needs --visuals")
    if a.xy_bounds and not (a.mode == "single-floor" or a.suggest_route):
        p.error("No single-floor calculation requested")
    if a.mode in ("primitive-repair", "single-floor") and (a.roi or a.layer != 1):
        p.error("Selected mode does not support changing layer or 3D ROI")
    for vals in (a.roi, a.visual_roi, a.xy_bounds):
        if vals:
            lo, hi = np.asarray(vals).reshape(2, -1)
            if not np.isfinite(vals).all() or np.any(lo >= hi):
                p.error("Invalid bounding box")
    roi = np.array(a.roi).reshape(2, 3) if a.roi else None
    out = a.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error("Use an empty output path to preserve prior evidence")
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    record = {
        "options": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
        },
        "status": "incomplete",
    }
    write_json(out / "run.json", record)
    try:
        source = a.snapshot or out / "source"
        if a.project:
            with (out / "snapshot.log").open("w") as log:
                subprocess.run(
                    [
                        str(ROOT / "scripts/snapshot.sh"),
                        str(a.project.resolve()),
                        a.scene,
                        str(source),
                        str(a.frames),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=300,
                )
        snap = Snapshot(source)
        model = out / "model"
        record["source"] = {
            k: snap.doc.get(k) for k in ("engine", "source", "frames", "seed")
        }
        record["snapshot_sha256"] = {
            f: hashlib.sha256((source / f).read_bytes()).hexdigest()
            for f in ["scene.json", "buffers.bin"]
        }
        record["source_warnings"] = snap.doc.get("warnings", [])
        record["extraction_s"] = round(time.monotonic() - start, 3)
        if a.mode == "single-floor":
            from .support import recover

            recover(snap, model, xy_bounds=a.xy_bounds)
            (model / "route.json").rename(model / "candidate.json")
        else:
            if a.mode == "primitive-repair":
                gs, report = proposed(snap)
            else:
                gs, report = convert(snap, roi, a.layer, a.mode)
            export(gs, model, report)
        info = audit(model)
        write_json(model / "audit.json", info)
        if not info["serialization_ok"]:
            raise ValueError("Model audit failed. Inspect model/audit.json")
        record["model_shapes"] = info["n"]
        notes = []
        if info["conversion_issues"]:
            notes.append("Some input shapes were skipped. Inspect model/report.json.")
        if record["source_warnings"]:
            notes.append("Review source warnings before treating coverage as complete.")
        if info["heightfields"]:
            notes.append(
                "Test foot contacts on heightfields, including internal cell edges."
            )
        if a.mode == "single-floor":
            notes.append(
                "Only the estimated support floor and local barriers were reconstructed."
            )
        if a.visuals:
            from .appearance import build

            visual_box = np.array(a.visual_roi).reshape(2, 3) if a.visual_roi else roi
            build(snap, a.project, model, visual_box)
            visual = json.loads((model / "appearance.json").read_text())
            record["visuals"] = {
                "triangles": visual["triangles"],
                "albedo_textures": len(visual["textures"]),
            }
            if not visual["textures"]:
                notes.append(
                    "No supported albedo textures. Check custom shaders in Godot."
                )
        if a.route or a.suggest_route:
            from .route import check_flat

            line = a.route
            if a.suggest_route:
                if a.mode == "single-floor":
                    file = model / "candidate.json"
                else:
                    from .support import recover

                    recover(snap, out / "proposal", xy_bounds=a.xy_bounds)
                    file = out / "proposal/route.json"
                line = json.loads(file.read_text())
            route = check_flat(snap, model, line)
            record["route_eligible"] = route["eligible"]
            if not route["eligible"]:
                notes.append("Flat route rejected. See model/route_check.json.")
        record["notes"] = notes
        record["status"] = "review" if notes else "exported"
    except Exception as e:
        record["status"] = "failed"
        record["error"] = str(e)
        raise
    finally:
        record["wall_s"] = round(time.monotonic() - start, 3)
        write_json(out / "run.json", record)
    print("GREC_RESULT", out, record["status"], *record.get("notes", []), sep="\n")


if __name__ == "__main__":
    main()
