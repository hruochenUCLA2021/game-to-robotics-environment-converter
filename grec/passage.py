"""Compare Godot and simulator passage labels along a level straight line.

Run separately from conversion to preserve the route that was originally
selected. An open sample does not verify initial foot support or locomotion.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .scene import write_json
from .verification import verified_input

HERE = Path(__file__).resolve().parent
STEP = 0.125
TOLERANCE = 0.035


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def question(route, scene, layer):
    coords = np.asarray(route, dtype=float)
    if coords.shape != (5,) or not np.isfinite(coords).all() or not 0 < coords[4] <= 200:
        raise ValueError("Expected X Y Z yaw_degrees and length in (0, 200] metres")
    x, y, z, angle, length = coords
    u, v = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    distances = [STEP * i for i in range(math.floor(length / STEP) + 1)]
    if length > distances[-1]:
        distances.append(float(length))
    return dict(
        route=coords.tolist(),
        scene=scene,
        layer=layer,
        radius_m=0.28,
        center_m=0.36,
        offsets_m=[-0.27, 0.0, 0.27],
        half_ray_m=0.18,
        tolerance_m=TOLERANCE,
        distances_m=distances,
        stations=[[x + d * u, y + d * v, z, -v, u] for d in distances],
    )


def measure_mj(model, q):
    xml = ET.parse(model / "scene.xml").getroot()
    world = xml.find("worldbody")
    body = ET.SubElement(world, "body", name="__grec_test")
    ET.SubElement(body, "freejoint")
    ET.SubElement(
        body,
        "geom",
        name="__grec_sphere",
        type="sphere",
        size=str(q["radius_m"]),
        mass="1",
        contype="2",
        conaffinity="1",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    if m.nv != 6 or m.nq != 7:
        raise ValueError("Expected a static GREC world")
    d = mj.MjData(m)
    body_id = m.body("__grec_test").id
    probe = m.geom("__grec_sphere").id
    down = np.array([0.0, 0.0, -1.0])
    paths = {s["id"]: s["path"] for s in read(model / "shapes.json")}
    half = q["half_ray_m"]
    rows = []
    for x, y, z, a, b in q["stations"]:
        d.qpos[:3] = [x, y, z + q["center_m"]]
        mj.mj_fwdPosition(m, d)
        names = []
        for c in d.contact:
            if c.dist <= 0 and probe in c.geom:
                other = int(c.geom[1] if c.geom[0] == probe else c.geom[0])
                name = m.geom(other).name
                names.append(paths.get(name, name))
        row = [bool(names), min(names) if names else ""]
        for offset in q["offsets_m"]:
            p = np.array([x + a * offset, y + b * offset, z + half])
            distance = mj.mj_ray(m, d, p, down, None, 1, body_id, None)
            row.append(half - distance if 0 <= distance <= 2 * half else None)
        rows.append(row)
    return dict(version=mj.__version__, physics="MuJoCo CPU", rows=rows)


def states(rows, n):
    if len(rows) != n or not n:
        raise ValueError("Incomplete station batch")
    result = []
    for row in rows:
        if len(row) != 5 or not isinstance(row[0], bool) or not isinstance(row[1], str):
            raise ValueError("Invalid probe result")
        if any(
            v is not None and (type(v) not in (float, int) or not math.isfinite(v))
            for v in row[2:]
        ):
            raise ValueError("Invalid support height")
        supported = all(v is not None and abs(v) <= TOLERANCE for v in row[2:])
        result.append((row[0], supported))
    return result


def summarize(q, results):
    n = len(q["stations"])
    ref = states(results["godot"]["rows"], n)
    engines = {}
    for name, record in results.items():
        rows = record["rows"]
        s = states(rows, n)
        blocked = sum(hit for hit, _ in s)
        unsupported = sum(not floor for _, floor in s)
        label = "solid" if blocked else "unsupported" if unsupported else "open"
        indices = [i for i in range(n) if s[i] != ref[i]]
        first = None
        if indices:
            j = indices[0]
            first = dict(
                index=j,
                along_m=q["distances_m"][j],
                xyz_m=q["stations"][j][:3],
                godot=results["godot"]["rows"][j],
                target=rows[j],
            )
        engines[name] = dict(
            label=label,
            version=record["version"],
            physics=record["physics"],
            blocked=blocked,
            unsupported=unsupported,
            first_blocker_counts=dict(Counter(r[1] for r in rows if r[0])),
            station_changes=len(indices),
            first_change=first,
        )
    labels = {e["label"] for e in engines.values()}
    return dict(
        route=q["route"],
        scene=q["scene"],
        layer=q["layer"],
        stations=n,
        engines=engines,
        labels_agree=len(labels) == 1,
        all_open=labels == {"open"},
        station_bits_agree=all(e["station_changes"] == 0 for e in engines.values()),
        scope="Sampled static overlap and local support. Check rear feet, contacts, reachability and motion separately.",
    )


def run_engine(name, args, out, env=None):
    log = out / (name + ".log")
    with log.open("w") as stream:
        r = subprocess.run(args, timeout=240, stdout=stream, stderr=subprocess.STDOUT, env=env)
    failed = r.returncode or not (out / (name + ".json")).is_file()
    if name.startswith("godot") and "ERROR:" in log.read_text(errors="replace"):
        failed = True
    if failed:
        raise ValueError(f"{name} query unavailable, inspect {log}")
    return read(out / (name + ".json"))


def static_input(project, scene, model, route):
    if not (project / "project.godot").is_file() or not (project / ".godot").is_dir():
        raise ValueError("Supply a trusted imported Godot project")
    source = (project / scene[6:]).resolve()
    if (
        not scene.startswith("res://")
        or ".." in Path(scene[6:]).parts
        or Path(scene[6:]).is_absolute()
        or not source.is_relative_to(project.resolve())
        or not source.is_file()
    ):
        raise ValueError("Supply a res:// scene within this project")
    cfg = read(model / "report.json")
    run = model.parent / "run.json"
    options = read(run)["options"] if run.is_file() else {}
    if (
        cfg.get("source") != scene
        or cfg.get("freeze_bodies")
        or cfg.get("roi")
        or options.get("frames")
        or options.get("collision_mesh")
    ):
        raise ValueError(
            "Expected a static, uncropped export of this scene with native collision sources"
        )
    hashes = verified_input(model, require_route=route is None)
    line = read(model / "route.json") if route is None else route
    return cfg, hashes, line, source


def audit(args):
    cfg, hashes, line, source = static_input(args.project, args.scene, args.model, args.route)
    q = question(line, args.scene, cfg["layer"])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    queries = out / "stations.json"
    write_json(queries, q)
    data = {}
    godot = [
        HERE.parent / "scripts/godot.sh", "--path", args.project, "--script",
        HERE / "passage.gd", "--", queries,
    ]
    data["godot"] = run_engine("godot", [*godot, out / "godot.json"], out)
    filtered = None
    if "ignored_walls.json" in hashes:
        filtered = run_engine(
            "godot_filtered",
            [*godot, out / "godot_filtered.json", args.model.resolve() / "ignored_walls.json"],
            out,
        )
    data["mujoco"] = measure_mj(args.model, q)
    write_json(out / "mujoco.json", data["mujoco"])
    if args.isaac_python:
        env = os.environ.copy()
        for key in ("PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(key, None)
        env.update(
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            PATH=str(args.isaac_python.absolute().parent) + os.pathsep + env.get("PATH", ""),
        )
        for key, sub in [
            ("XDG_CACHE_HOME", "cache"),
            ("XDG_CONFIG_HOME", "config"),
            ("XDG_DATA_HOME", "data"),
        ]:
            dest = HERE.parent / ".work/isaac" / sub
            dest.mkdir(exist_ok=True, parents=True)
            env[key] = str(dest)
        data["isaac"] = run_engine(
            "isaac",
            [
                args.isaac_python.absolute(),
                "-u",
                HERE / "isaac_probe.py",
                args.model.resolve(),
                queries,
                out / "isaac.json",
            ],
            out,
            env,
        )
    report = summarize(q, data)
    # Keep the original reference and its disagreement counts unchanged.
    if filtered is not None:
        report["after_wall_filter"] = summarize(q, {**data, "godot": filtered})
        report["ignored_walls"] = [r["path"] for r in cfg["invisible_walls"]["ignored"]]
        data["godot_filtered"] = filtered
    log_summary = {}
    for backend in ("godot", "godot_filtered", "isaac"):
        log = out / (backend + ".log")
        if log.is_file():
            text = log.read_text(errors="replace")
            log_summary[backend] = dict(
                file=log.name,
                warnings=text.count("[Warning]") + text.count("WARNING:"),
                errors=text.count("[Error]") + text.count("ERROR:"),
                material_warnings=text.count("InternalFaceIndex"),
            )
    report.update(
        logs=log_summary,
        model_sha256=hashes,
        entry_sha256=digest(source),
        stations_sha256=digest(queries),
        measurements_sha256={k: digest(out / (k + ".json")) for k in data},
    )
    write_json(out / "passage.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--project",
        type=Path,
        required=True,
        help="Trusted Godot project, may execute project code",
    )
    p.add_argument("--scene", required=True)
    p.add_argument(
        "--model", type=Path, required=True, help="Directory containing scene.xml and scene.usdc"
    )
    p.add_argument(
        "--route",
        nargs=5,
        type=float,
        metavar=("X", "Y", "Z", "DEG", "M"),
        help="Omit to audit the stored eligible route",
    )
    p.add_argument("--isaac-python", type=Path, help="Optional separate Isaac Sim 5.1 interpreter")
    p.add_argument(
        "--out", type=Path, required=True, help="New directory for raw probes and the comparison"
    )
    strictness = p.add_mutually_exclusive_group()
    strictness.add_argument(
        "--require-open",
        action="store_true",
        help="Require the original Godot scene and all queried targets to be open",
    )
    strictness.add_argument(
        "--require-selected-open",
        action="store_true",
        help="Require Godot with the selected wall exclusions and all queried targets to be open",
    )
    try:
        args = p.parse_args()
        result = audit(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        p.exit(1, f"passage audit failed: {exc}\n")
    if any(log["errors"] for log in result["logs"].values()):
        print("Review the engine log errors recorded in passage.json before using this result.")
    print(json.dumps({k: v["label"] for k, v in result["engines"].items()}))
    if "after_wall_filter" in result:
        effective = result["after_wall_filter"]["engines"]
        print("After wall filter:", json.dumps({k: v["label"] for k, v in effective.items()}))
    print(f"{result['stations']} stations. Full report in {args.out / 'passage.json'}")
    if args.require_open and not result["all_open"]:
        p.exit(2)
    if args.require_selected_open and not result.get("after_wall_filter", result)["all_open"]:
        p.exit(2)


if __name__ == "__main__":
    main()
