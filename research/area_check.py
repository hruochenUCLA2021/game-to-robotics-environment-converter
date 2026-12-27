"""Compare static Area3D point hits with the complete sampled Go2 collision geometry.

Use a trusted, imported project for native Godot checks or --standalone for analytical regions.
This is a geometry check. It does not run the game's sensor callbacks.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np

from grec.areas import area_index
from grec.events import PointTask, transitions
from grec.go2 import ROOT
from grec.scene import C, Snapshot, write_json
from grec.verification import verified_input

from .mj_walk import MJRunner, robot_model
from .render_walk import trace_for
from .usd_replay import pose_at

NATIVE_KINDS = {
    "SphereShape3D",
    "CylinderShape3D",
    "CapsuleShape3D",
    "BoxShape3D",
    "ConvexPolygonShape3D",
    "ConcavePolygonShape3D",
}


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sensors(snap, areas, names, layer):
    if not names or len(names) != len(set(names)) or not 0 < layer < 2**32:
        raise ValueError("Choose distinct area paths and a nonzero 32-bit robot layer")
    if areas != area_index(snap):
        raise ValueError("Area index differs from the static snapshot")
    entries = []
    for name in names:
        matches = [x for x in areas["areas"] if x["path"] == name]
        if len(matches) != 1 or matches[0].get("monitoring") is not True:
            raise ValueError("Unknown or inactive area " + name)
        a = matches[0]
        active = 0
        shapes = []
        for s in a["shapes"]:
            c = dict(snap.doc["colliders"][s["index"]])
            if c["kind"] not in NATIVE_KINDS or c.get("original"):
                raise ValueError("Expected a supported CollisionShape3D under " + name)
            if not c["disabled"] and c["mask"] & layer:
                active += 1
            if "points" in c:
                pos, n = c.pop("points")
                data = snap.buf[pos : pos + n]
                if len(data) != n or n < 12 or pos < 0:
                    raise ValueError("Invalid mesh data for " + name)
                c["points_sha256"] = hashlib.sha256(data).hexdigest()
            shapes.append(c)
        if not active:
            raise ValueError("No enabled shape monitors this layer under " + name)
        entries.append(dict(path=name, shapes=shapes))
    return entries


def robot_shapes(m):
    kinds = {
        mj.mjtGeom.mjGEOM_BOX: "box",
        mj.mjtGeom.mjGEOM_CYLINDER: "cylinder",
        mj.mjtGeom.mjGEOM_SPHERE: "sphere",
    }
    records = []
    for i in range(m.ngeom):
        body = m.geom_bodyid[i]
        if body == 0 or not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        if m.geom_type[i] not in kinds:
            raise ValueError("Unsupported Go2 collider")
        records.append(
            dict(
                geom=i,
                body=m.body(int(body)).name,
                name=m.geom(i).name,
                kind=kinds[m.geom_type[i]],
                size=m.geom_size[i].tolist(),
            )
        )
    if not 0 < len(records) <= 30:
        raise ValueError("Expected 1 to 30 articulated collision shapes")
    return records


def godot_poses(sim, parts, rows):
    # Local axes change as well as world axes. A Z cylinder in MuJoCo
    # becomes a Y cylinder in Godot. Columns are packed in Basis order.
    ids = [p["geom"] for p in parts]
    packed = np.empty((len(rows), 3 + 12 * len(ids)), dtype="<f4")
    packed[:, :3] = rows[:, 1:4] @ C
    batch = packed[:, 3:].reshape(len(rows), len(parts), 4, 3)
    for i, row in enumerate(rows):
        pose_at(sim, row)
        basis = C.T @ sim.d.geom_xmat[ids].reshape(-1, 3, 3) @ C
        batch[i, :, :3] = basis.transpose(0, 2, 1)
        batch[i, :, 3] = sim.d.geom_xpos[ids] @ C
    if not np.isfinite(packed).all():
        raise ValueError("Non-finite Go2 poses")
    return packed


def query(project, out, scene, entries, parts, packed):
    write_json(
        out / "queries.json",
        dict(scene=scene, areas=entries, robot=parts, samples=len(packed)),
    )
    packed.tofile(out / "poses.f32")
    with (out / "godot.log").open("w") as stream:
        ret = subprocess.run(
            [
                ROOT / "scripts/godot.sh",
                "--path",
                project,
                "--script",
                ROOT / "grec/area_probe.gd",
                "--",
                out / "queries.json",
                out / "poses.f32",
                out / "hits.json",
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=240,
        )
    log = (out / "godot.log").read_text(errors="replace")
    if ret.returncode or "ERROR:" in log or "GREC_AREA_CHECK " not in log:
        raise ValueError(f"Native area query failed. Inspect {out / 'godot.log'}")
    raw = np.asarray(read(out / "hits.json"))
    if (
        raw.shape != (len(packed), len(entries))
        or raw.dtype.kind not in "iu"
        or (raw < 0).any()
        or (raw >= 2 ** (len(parts) + 1)).any()
    ):
        raise ValueError("Incomplete or invalid native area results")
    return raw


def describe(flags, points, areas, name, layer, parts):
    native = flags & 1 != 0
    result = dict(
        godot_point=transitions(native),
        godot_robot=transitions(flags > 1, flags, parts),
    )
    try:
        task = PointTask(areas, name, robot_layer=layer)
    except ValueError as exc:
        result.update(point_check="unavailable", reason=str(exc))
    else:
        predicted = np.logical_or.reduce(
            [contains(points) for contains in task.volumes]
        )
        diff = np.flatnonzero(predicted != native)
        result.update(
            point_check="review" if len(diff) else "matched",
            disagreements=len(diff),
            first_disagreements=diff[:20],
            converted_point=transitions(predicted),
        )
    return result


def capture(model, project):
    source = model.parent / "source"
    run = read(model.parent / "run.json")
    if run["source"]["frames"] != 0:
        raise ValueError("Only detached, frame-zero conversions can be checked")
    for file in ["scene.json", "buffers.bin"]:
        if sha(source / file) != run["snapshot_sha256"][file]:
            raise ValueError("Source snapshot changed since conversion")
    snap = Snapshot(source)
    scene = snap.doc["source"]
    path = (project / scene.removeprefix("res://")).resolve()
    if (
        not scene.startswith("res://")
        or not path.is_relative_to(project)
        or not path.is_file()
        or not (project / "project.godot").is_file()
        or not (project / ".godot").is_dir()
        or scene != read(model / "report.json")["source"]
    ):
        raise ValueError("Expected the original imported project for this static scene")
    return snap


def local_query(directory, sim, parts, rows, sensor, names):
    ids = [p["geom"] for p in parts]
    hits = []
    for row in rows:
        pose_at(sim, row)
        hits.append(
            sensor.measure(row[1:4], sim.d.geom_xpos[ids], sim.d.geom_xmat[ids])
        )
    write_json(
        directory / "queries.json",
        dict(areas=[dict(path=name) for name in names], robot=parts, samples=len(rows)),
    )
    write_json(directory / "hits.json", hits)
    return np.asarray(hits)


def check(model, trials, project, out, names, layer=None):
    model, trials, out = [Path(p).resolve() for p in (model, trials, out)]
    scene = read(model / "report.json")["source"]
    hashes = verified_input(model, require_route=True)
    areas = read(model / "areas.json")
    receipt = read(trials / "input.json")
    task = read(model / "route_check.json").get("area_task")
    if receipt["model_sha256"] != hashes or receipt.get("area_task") != task:
        raise ValueError("Trial receipt belongs to a different model or task")
    if layer is None:
        layer = task["robot_layer"] if task else 1
    if not names or len(names) != len(set(names)):
        raise ValueError("Choose distinct area paths")
    if project is not None:
        project = Path(project).resolve()
        entries = sensors(capture(model, project), areas, names, layer)
    else:
        tasks = [PointTask(areas, name, robot_layer=layer) for name in names]
    info = read(trials / "summary.json")
    runs = info["trials"]
    if (
        not runs
        or [t["trial"] for t in runs] != list(range(receipt["requested_trials"]))
        or any(
            t["seed"] != receipt.get("first_seed", 1701) + i for i, t in enumerate(runs)
        )
    ):
        raise ValueError("Expected a complete Go2 trial set")
    sim = MJRunner(robot_model())
    parts = robot_shapes(sim.m)
    if project is None:
        from grec.sensing import BodySensor

        sensor = BodySensor(parts, tasks)
    out.mkdir(parents=True, exist_ok=False)
    measured = []
    for trial in runs:
        j = trial["trial"]
        trace = trials / f"trial_{j:02}.csv"
        _, rows = trace_for(model, trace, require_visuals=False)
        directory = out / trace.stem
        if project is not None:
            packed = godot_poses(sim, parts, rows)
            raw = query(project, directory, scene, entries, parts, packed)
            results = {
                name: describe(raw[:, idx], rows[:, 1:4], areas, name, layer, parts)
                for idx, name in enumerate(names)
            }
        else:
            raw = local_query(directory, sim, parts, rows, sensor, names)
            results = {
                name: dict(
                    converted_point=transitions(flags & 1 != 0),
                    mujoco_robot=transitions(flags > 1, flags, parts),
                )
                for name, flags in zip(names, raw.T, strict=True)
            }
        record = dict(
            trial=j,
            seed=trial["seed"],
            samples=len(rows),
            trace_sha256=sha(trace),
            areas=results,
        )
        write_json(directory / "report.json", record)
        measured.append(record)
        print("GREC_AREA_TRIAL", j, len(rows), flush=True)
    result = dict(
        schema="grec.area_check/1",
        sensor="godot_robot" if project is not None else "mujoco_robot",
        source=scene,
        backend=info["backend"],
        robot_layer=layer,
        robot=parts,
        model_sha256=hashes,
        areas_sha256=sha(model / "areas.json"),
        control_hz=50,
        samples=sum(t["samples"] for t in measured),
        trials=measured,
        scope="Godot point and individual Go2 solid intersections, sampled at 50 Hz. Isolated original sensor shapes on a queryable layer, filtered by authored monitoring and mask. No swept motion, gameplay, reward or solver contact offsets."
        if project is not None
        else "Analytic areas with sampled base and Go2 primitive intersections using MuJoCo geometry distances. No Godot reference, swept motion, gameplay, reward or solver contact offsets.",
    )
    write_json(out / "summary.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("trials", type=Path)
    method = p.add_mutually_exclusive_group(required=True)
    method.add_argument(
        "--standalone",
        action="store_true",
        help="Use exported analytic volumes and MuJoCo distances without the source project.",
    )
    method.add_argument(
        "--project",
        type=Path,
        help="Trusted Godot project matching run.json and source/",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--area",
        action="append",
        required=True,
        help="Exact path in areas.json. Repeat for more sensors.",
    )
    p.add_argument(
        "--robot-layer",
        type=int,
        help="Robot layer bitmask. Defaults to the recorded task layer or 1",
    )
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        p.error("Choose a new output folder")
    try:
        result = check(a.model, a.trials, a.project, a.out, a.area, a.robot_layer)
    except (
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        OSError,
        subprocess.TimeoutExpired,
    ) as exc:
        p.error(str(exc))
    for name in a.area:
        rows = [r["areas"][name] for r in result["trials"]]
        if a.standalone:
            print(
                "GREC_AREA",
                name,
                "point visits",
                sum(r["converted_point"]["inside_samples"] > 0 for r in rows),
                "robot visits",
                sum(r["mujoco_robot"]["inside_samples"] > 0 for r in rows),
                "MuJoCo analytic query",
            )
            continue
        print(
            "GREC_AREA",
            name,
            "point visits",
            sum(r["godot_point"]["inside_samples"] > 0 for r in rows),
            "robot visits",
            sum(r["godot_robot"]["inside_samples"] > 0 for r in rows),
            "disagreeing point samples",
            sum(r["disagreements"] for r in rows)
            if all("disagreements" in r for r in rows)
            else "unavailable",
        )


if __name__ == "__main__":
    main()
