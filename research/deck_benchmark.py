"""Procedural, asset-free ground for the two-checkpoint Go2 sensitivity study.

Run from the project root after acquiring the pinned upstream robot and ONNX files.
The shipped CSV is a reference for comparison, never an input to the simulation.
"""

import argparse
import csv
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import onnx
import onnxruntime as ort

from grec.contacts import Monitor
from grec.go2 import ROOT, Policy
from grec.trials import ROUTES, basis, initial
from research.mj_walk import MJRunner, robot_model

MODELS = ROOT / "references/repos/go2_rl_ws/src/unitree_ros2_python/share/models"
WEIGHTS = {
    "flat_policy_v5": "87b7ea6f7a921eba89073c2c12e5cb26df5049769f524be6664bb289f0b84725",
    "flat_policy_v6": "c5eb52f4b4179e9ab6ab6edb0d69c9a93a8408c059e8a6c1bd70d9cc8dcf6f22",
}
ROBOT_SHA = "50adb09a4365293e2acdaf2010ae35a82b0f09fea18ae51806fef91e310ed04a"
ROUTE = (8.999046682645508, -26.10429534341307, 0.049999997019767706, 27.0, 9.1)
GRIDS = [(1, 1), (3, 2), (12, 8), (48, 32)]
DT_CTRL = 0.02
N_ORIG = int((ROUTE[-1] / 0.4 + 3.0) / DT_CTRL)
SECONDARY = 60.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_deck(path, nx, ny):
    """Generate exactly adjacent boxes in metres. Match the original MJCF rounding."""
    scene = ET.Element("mujoco", model="isolated_deck")
    world = ET.SubElement(scene, "worldbody")
    dx, dy = 12.0 / nx, 8.0 / ny
    hz = 0.0249999985099
    for i in range(nx):
        for j in range(ny):
            x, y = 6.2 + (i + 0.5) * dx, -28.6 + (j + 0.5) * dy
            ET.SubElement(
                world,
                "geom",
                type="box",
                name=f"deck_{i}_{j}",
                pos=f"{x:.12g} {y:.12g} {hz:.12g}",
                quat="1 0 0 0",
                friction="0.8 0.005 0.0001",
                group="0",
                size=f"{dx / 2:.12g} {dy / 2:.12g} {hz:.12g}",
            )
    ET.indent(scene)
    ET.ElementTree(scene).write(path, encoding="utf-8")


def verify_robot():
    robot = ROOT / "references/repos/mujoco_menagerie/unitree_go2/go2.xml"
    require(
        hashlib.sha256(robot.read_bytes()).hexdigest() == ROBOT_SHA,
        "Unexpected Go2 XML",
    )
    require(mj.__version__ == "3.9.0", "Reference run requires MuJoCo 3.9.0")


def actor_layers(name):
    file = MODELS / (name + ".onnx")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    require(digest == WEIGHTS[name], "Unexpected actor checkpoint " + name)
    model = onnx.load(file, load_external_data=False)
    require(
        [n.op_type for n in model.graph.node] == ["Gemm", "Elu"] * 3 + ["Gemm"], name
    )
    params = {p.name: onnx.numpy_helper.to_array(p) for p in model.graph.initializer}
    layers = [
        (params[f"actor.{j}.weight"], params[f"actor.{j}.bias"]) for j in (0, 2, 4, 6)
    ]
    actor = Policy(ROOT / "results/go2" / f"flat_{name[-2:]}.npz")
    if name == "flat_policy_v5":
        require(
            all(
                np.array_equal(a, b)
                for pair, baseline in zip(layers, actor.layers, strict=True)
                for a, b in zip(pair, baseline, strict=True)
            ),
            "Cached v5 differs from ONNX",
        )
    actor.layers = layers
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    runtime = ort.InferenceSession(str(file), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1701)
    max_err = max(
        float(
            np.max(
                np.abs(
                    actor.infer(x)
                    - runtime.run(None, {runtime.get_inputs()[0].name: x[None]})[0][0]
                )
            )
        )
        for x in rng.normal(size=(128, 45)).astype("f")
    )
    require(max_err < 1e-4, "ONNX mismatch")
    return layers, max_err


def rollout(sim, index, weights):
    """Replay the existing task to 60 s, retaining its original sample cutoff."""
    x, y, z, angle, length = ROUTES["deck"]
    p, yaw, u, v = initial("deck", index)
    sim.reset(p.copy(), yaw)
    sim.policy.layers = weights
    sim.monitor.reset()
    profile = []
    feet = []
    status = "timeout"
    for i in range(1 + int(SECONDARY / DT_CTRL)):
        pos, quat, _, _, joints, _ = sim.state()
        r = basis(quat)
        heading = math.atan2(r[1, 0], r[0, 0]) - math.radians(angle)
        heading = math.atan2(math.sin(heading), math.cos(heading))
        delta = pos[:2] - [x, y]
        along = delta @ u
        side = delta @ v
        h = pos[2] - z
        cmd = np.array(
            [
                0.78,
                float(np.clip(-0.48 * side, -0.25, 0.25)),
                float(np.clip(-1.6 * heading - 0.12 * side, -0.5, 0.5)),
            ]
        )
        profile.append(np.r_[i * DT_CTRL, pos, quat, along, side, h, cmd, joints])
        feet.append(sim.contacts() if i else np.zeros(4))
        require(
            np.isfinite(profile[-1]).all() and np.isfinite(feet[-1]).all(),
            "Invalid trajectory",
        )
        if h < 0.15 or r[2, 2] < 0.5:
            status = "fall"
            break
        if abs(side) > 1.0:
            status = "off_route"
            break
        if along >= length:
            status = "reached"
            break
        if i < int(SECONDARY / DT_CTRL):
            sim.step(cmd)
    trace = np.asarray(profile)
    loads = np.asarray(feet)
    early = trace[:N_ORIG]
    # 50 Hz force samples at the last substep, 2 <= t < 10 s. FL, FR, RL, RR.
    active = loads[100:500] > 2.0
    count = np.bincount(active.sum(axis=1), minlength=5)
    diagonals = np.sum(
        (active[:, 0] & active[:, 3] | active[:, 1] & active[:, 2])
        & (active.sum(axis=1) == 2)
    )
    actual = sim.monitor.summary()
    rec = {
        "seed": index + 1701,
        "first_horizon_status": status if i < N_ORIG else "timeout",
        "first_horizon_last_t": early[-1, 0],
        "first_horizon_along_m": early[-1, 8],
        "status_at_60s": status,
        "last_time_s": i * DT_CTRL,
        "final_m": float(along),
        "opposed_steps": actual["opposed_steps"],
        "first_opposition_s": actual["first"][0] if actual["first"] else None,
        "first_pair": actual["first_contact_pair"],
        "feet_counts": count.tolist(),
        "diagonal_two": int(diagonals),
        "pose_sha256": hashlib.sha256(trace.astype("<f8").tobytes()).hexdigest(),
    }
    return rec, trace, loads


def run_experiment(out, original=None):
    verify_robot()
    out.mkdir(parents=True, exist_ok=False)
    ROUTES["deck"] = ROUTE
    data = {}
    rows = []
    for name, actor_sha in WEIGHTS.items():
        weights, err = actor_layers(name)
        for nx, ny in GRIDS:
            n = nx * ny
            tag = f"{name}_{n}"
            path = out / tag
            path.mkdir()
            if original is None:
                scene = path / "scene.xml"
                build_deck(scene, nx, ny)
            else:
                scene = original / f"parts_{n}" / "scene.xml"
            sim = MJRunner(robot_model(scene), policy_name=f"eppl-{name[-2:]}")
            sim.monitor = Monitor(sim)
            records = []
            for index in range(10):
                rec, trace, loads = rollout(sim, index, weights)
                if original is not None and name == "flat_policy_v5":
                    file = scene.parent / "mujoco" / f"trial_{index:02}.csv"
                    pilot = np.loadtxt(file, delimiter=",", skiprows=1)
                    full = np.column_stack((trace[:, :14], loads, trace[:, 14:]))
                    require(
                        np.array_equal(
                            np.char.mod("%.8g", full[:N_ORIG]).astype(float), pilot
                        ),
                        str(file),
                    )
                    rec["original_csv_all_columns_matched"] = True
                np.savez_compressed(
                    path / f"trial_{index:02}.npz",
                    pose_and_commands=trace,
                    normal_loads=loads,
                )
                records.append(rec)
                rows.append(
                    dict(
                        model=name,
                        tiles=n,
                        seed=rec["seed"],
                        early=rec["first_horizon_status"],
                        at60=rec["status_at_60s"],
                        t_end_s=round(rec["last_time_s"], 3),
                        early_m=round(rec["first_horizon_along_m"], 6),
                        end_m=round(rec["final_m"], 6),
                        first_opposition_s=rec["first_opposition_s"],
                        opposed_steps=rec["opposed_steps"],
                        **{f"feet_{k}": v for k, v in enumerate(rec["feet_counts"])},
                        diagonal_two=rec["diagonal_two"],
                        pose_sha256=rec["pose_sha256"],
                    )
                )
            data[tag] = {
                "model": name,
                "sha256": actor_sha,
                "onnx_max_abs_error": err,
                "tiles": n,
                "timestep": 0.005,
                "control_hz": 50,
                "first_horizon_frames": N_ORIG,
                "original_nominal_deadline_s": 25.75,
                "second_deadline_s": SECONDARY,
                "first_reached": sum(
                    r["first_horizon_status"] == "reached" for r in records
                ),
                "second_reached": sum(r["status_at_60s"] == "reached" for r in records),
                "original_horizon_flagged": sum(
                    r["first_opposition_s"] is not None
                    and r["first_opposition_s"] <= N_ORIG * DT_CTRL
                    for r in records
                ),
                "trials": records,
            }
            info = data[tag]
            print(
                tag,
                "early",
                info["first_reached"],
                "60 s",
                info["second_reached"],
                "flagged",
                info["original_horizon_flagged"],
                flush=True,
            )
            (out / "summary.json").write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
            with (out / "trials.csv").open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(rows[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/isolated_deck")
    run_experiment(parser.parse_args().out)
