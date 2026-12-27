"""Check measured point or robot entries against an explicitly requested static area task."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .events import replay, transitions
from .scene import write_json
from .verification import verified_input


def read(path):
    return json.loads(path.read_text())


def task_record(model, folder):
    hashes = verified_input(model, require_route=True)
    check = read(model / "route_check.json")
    options = check.get("area_task")
    if not options or options.get("schema") != "grec.area_route/1":
        raise ValueError("Export a route with --target-area or --avoid-area first")
    receipt = read(folder / "input.json")
    if receipt.get("area_task") != options or receipt["model_sha256"] != hashes:
        raise ValueError("Trial receipt belongs to a different task or model")
    return options, receipt


def sensor_name(summary):
    if summary is None:
        return None
    name = summary.get("sensor", "godot_robot")
    if name not in ("godot_robot", "mujoco_robot"):
        raise ValueError("Unknown overlap sensor")
    return name


def body_hits(report_dir, trial, options, receipt, summary=None):
    """Check that a native overlap report and raw flags belong to this exact run."""
    folder = Path(report_dir)
    result = read(folder / "summary.json") if summary is None else summary
    source = sensor_name(result)
    if (
        result.get("schema") != "grec.area_check/1"
        or result["control_hz"] != 50
        or result["model_sha256"] != receipt["model_sha256"]
        or result["areas_sha256"] != options["areas_sha256"]
        or result["robot_layer"] != options["robot_layer"]
        or result["backend"] != read(trial.parent / "summary.json")["backend"]
        or len(result["trials"]) != receipt["requested_trials"]
    ):
        raise ValueError("Body report belongs to a different run or layer")
    matches = [
        r for r in result["trials"] if "trial_%02d.csv" % r["trial"] == trial.name
    ]
    if (
        len(matches) != 1
        or matches[0]["trace_sha256"] != hashlib.sha256(trial.read_bytes()).hexdigest()
    ):
        raise ValueError("Body report belongs to a different trajectory")
    record = matches[0]
    query = read(folder / trial.stem / "queries.json")
    raw = np.asarray(read(folder / trial.stem / "hits.json"))
    paths = [row["path"] for row in query["areas"]]
    parts = query["robot"]
    with trial.open() as stream:
        samples = sum(1 for line in stream if line.strip()) - 1
    if (
        len(set(paths)) != len(paths)
        or parts != result["robot"]
        or not 0 < len(parts) <= 30
        or query["samples"] != samples
        or record["samples"] != samples
        or raw.shape != (samples, len(paths))
        or raw.dtype.kind not in "iu"
        or (raw < 0).any()
        or (raw >= 2 ** (len(parts) + 1)).any()
    ):
        raise ValueError("Incomplete or malformed body overlap data")
    hits = {}
    for name in [options["target"], *options["avoid"]]:
        if not name:
            continue
        if name not in paths or name not in record["areas"]:
            raise ValueError("Missing required area in body report: " + name)
        flags = raw[:, paths.index(name)]
        checked = transitions(flags > 1, flags, parts)
        if checked != record["areas"][name][source]:
            raise ValueError("Body report disagrees with the raw overlap data")
        hits[name] = checked["events"]
    return hits


def body_score(events, reward):
    valid = not events or events[0]["event"] != "initial_inside"
    count = 0
    ledger = []
    for e in events:
        enter = e["event"] == "enter"
        count += int(enter)
        ledger.append(
            dict(
                e,
                inside=e["event"] != "exit",
                reward=reward if valid and enter and count == 1 else 0.0,
            )
        )
    return dict(
        entries=count, total_reward=reward if valid and count else 0.0, events=ledger
    )


def collection(model, trial, body_report=None):
    """Select only the isolated art of a pure trigger at its first measured entry."""
    options, receipt = task_record(model, trial.parent)
    summary = (
        read(Path(body_report) / "summary.json") if body_report is not None else None
    )
    source = sensor_name(summary)
    target = options["target"]
    if not target:
        raise ValueError("--collect-target requires a route with --target-area")
    areas = read(model / "areas.json")["areas"]
    matching = [a for a in areas if a["path"] == target and a["role"] == "trigger_only"]
    if len(matching) != 1:
        raise ValueError("Collection requires an unambiguous trigger-only target")
    paths = set(matching[0]["visuals"])
    groups = []
    for item in read(model / "appearance.json")["groups"]:
        nodes = set(item["nodes"])
        if not nodes.intersection(paths):
            continue
        if not nodes.issubset(paths) or item.get("target_area") != target:
            raise ValueError("Target shares a visual group with other scene nodes")
        groups.append(dict(name=item["group"], mjcf=bool(item["mjcf_triangles"])))
    if not groups:
        raise ValueError("No visible target geometry in this export")
    if body_report is None:
        result = replay(model, trial, target, robot_layer=options["robot_layer"])
    else:
        result = body_score(
            body_hits(body_report, trial, options, receipt, summary)[target], 0.0
        )
    first = result["events"][0] if result["events"] else None
    if first and first["event"] != "enter":
        first = None
    return dict(
        target=target,
        groups=groups,
        sample=first["sample"] if first else None,
        time_s=first["time_s"] if first else None,
        scope="Replay-only visibility from the first measured base entry. Physics and rewards are unchanged."
        if body_report is None
        else (
            "Visibility from the first sampled Godot overlap of any Go2 collider. Physics and rewards are unchanged."
            if source == "godot_robot"
            else "Visibility from the first sampled MuJoCo overlap of any Go2 collider. Physics and rewards are unchanged."
        ),
        **(
            {
                "geoms": first["geoms"] if first else [],
                "sensor": source,
            }
            if body_report is not None
            else {}
        ),
    )


def evaluate(model, folder, reward=0.0, *, body_report=None):
    model, folder = Path(model), Path(folder)
    options, receipt = task_record(model, folder)
    summary = (
        read(Path(body_report) / "summary.json") if body_report is not None else None
    )
    source = sensor_name(summary)
    if not np.isfinite(reward) or (reward and not options["target"]):
        raise ValueError("Use a finite first-entry reward with a selected target")
    info = read(folder / "summary.json")
    n = receipt["requested_trials"]
    trials = info["trials"]
    if (
        info["control_hz"] != 50
        or info["route_params"] != read(model / "route.json")
        or not trials
        or [t["trial"] for t in trials] != list(range(n))
        or (
            "first_seed" in receipt
            and any(
                t["seed"] != receipt["first_seed"] + i for i, t in enumerate(trials)
            )
        )
    ):
        raise ValueError("Incomplete trial set or mismatched route or control rate")
    rows = []
    for record in trials:
        path = folder / f"trial_{record['trial']:02}.csv"
        data = np.genfromtxt(path, names=True, delimiter=",", ndmin=1)
        if (
            not len(data)
            or not {"t", "along", "x", "y", "z"}.issubset(data.dtype.names or ())
            or not all(
                np.isfinite(data[k]).all() for k in ("t", "along", "x", "y", "z")
            )
            or not np.allclose(data["t"], np.arange(len(data)) / 50, rtol=0, atol=1e-5)
            or not np.isclose(data["t"][-1], record["elapsed_s"], rtol=0, atol=1e-4)
        ):
            raise ValueError(f"Missing or mistimed trial samples in {path.name}")
        x, y, _, yaw, _ = info["route_params"]
        angle = np.deg2rad(yaw)
        along = (data["x"] - x) * np.cos(angle) + (data["y"] - y) * np.sin(angle)
        if not np.allclose(data["along"], along, rtol=1e-6, atol=2e-5):
            raise ValueError(
                "Along-route distances disagree with the measured positions"
            )
        if (
            record["status"] == "reached"
            and data["along"][-1] < info["route_params"][-1] - 1e-5
        ):
            raise ValueError("Arrival record disagrees with the trajectory")

        measured = (
            body_hits(body_report, path, options, receipt, summary)
            if body_report is not None
            else None
        )

        def run(name, value=0.0):
            if measured is not None:
                return body_score(measured[name], value)
            return replay(
                model,
                path,
                name,
                robot_layer=options["robot_layer"],
                first_entry_reward=value,
                require_outside_start=True,
            )

        target = run(options["target"], reward) if options["target"] else None
        avoid = {k: run(k) for k in options["avoid"]}
        clear = not any(evt["inside"] for a in avoid.values() for evt in a["events"])
        entered = target["entries"] > 0 if target else None
        valid_start = (
            (not target["events"] or target["events"][0]["event"] != "initial_inside")
            if target
            else None
        )
        rows.append(
            dict(
                seed=record["seed"],
                trial=record["trial"],
                status=record["status"],
                trajectory_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                samples=len(data),
                passed=record["status"] == "reached"
                and clear
                and entered is not False
                and valid_start is not False,
                target_started_outside=valid_start,
                target_entered=entered,
                excluded_clear=clear,
                first_entry_reward=reward,
                reward=target["total_reward"] if target else 0.0,
                target_events=target["events"] if target else [],
                avoid_events={k: a["events"] for k, a in avoid.items()},
            )
        )
    return dict(
        schema="grec.task_results/1",
        task=options,
        backend=info["backend"],
        model_sha256=receipt["model_sha256"],
        passed=sum(r["passed"] for r in rows),
        n=n,
        first_entry_reward=reward,
        total_reward=sum(r["reward"] for r in rows),
        trials=rows,
        scope="Arrival plus sampled base-point entries into static regions. No full-body or swept collision test, moving scripts or training. Reward is post-processing only."
        if body_report is None
        else (
            "Arrival plus sampled Godot intersections using individual Go2 solids. Static regions only. No swept test, scripts or training. Reward is post-processing only."
            if source == "godot_robot"
            else "Arrival plus sampled MuJoCo intersections using individual Go2 solids. Static analytic regions only. No swept test, scripts or training. Reward is post-processing only."
        ),
        **({"sensor": source} if body_report is not None else {}),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument(
        "--body-report",
        type=Path,
        help="Use verified Go2 overlaps in this research.area_check output directory.",
    )
    p.add_argument("--first-entry-reward", type=float, default=0.0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        p.error("Choose an unused output file")
    try:
        result = evaluate(
            a.model, a.trials, a.first_entry_reward, body_report=a.body_report
        )
    except (KeyError, ValueError, OSError, IndexError, TypeError) as exc:
        p.error(str(exc))
    write_json(a.out, result)
    print(
        "GREC_TASK",
        result["passed"],
        "/",
        result["n"],
        "reward",
        result["total_reward"],
        a.out,
    )


if __name__ == "__main__":
    main()
