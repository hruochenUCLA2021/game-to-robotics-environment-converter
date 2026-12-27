"""Audit individual feet in 50 Hz Go2 logs, independently of a successful arrival."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from grec.gait import LEGS, THRESHOLD_N, cruise, loads, longest
from grec.verification import verified_input
from research.mj_walk import MJRunner, robot_model


def cycles(heights):
    """Count distinct lifts through 10 mm. Reset only below 5 mm."""
    n = 0
    swinging = True
    for h in heights:
        if h < 0.005:
            swinging = False
        elif h > 0.010 and not swinging:
            swinging = True
            n += 1
    return n


def metrics(t, positions, orientations, radii, floor, forces, heights):
    """Quantify motion of each foot and approximate the velocity at a spherical contact patch."""
    result = loads(t, forces)
    if not result["measured"]:
        return result
    use = cruise(t)
    p = positions[use]
    R = orientations[use]
    h = p[:, :, 2] - radii - np.asarray(floor)[use, None]
    stride = np.diff(t[use])
    # Midpoint kinematics. Use the angular velocity of the rigid foot, not
    # just its centre velocity. This is an estimate between logged poses.
    relative = R[1:] @ np.swapaxes(R[:-1], 2, 3)
    ang = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 4, 3)
    tangential = (
        np.diff(p, axis=0)[:, :, :2] + ang[:, :, [1, 0]] * [-1.0, 1.0] * radii[:, None]
    ) / stride[:, None, None]
    speed = np.linalg.norm(tangential, axis=-1)
    pressed = forces[use] > THRESHOLD_N
    legs = {}
    for i, name in enumerate(LEGS):
        pair = pressed[1:, i] & pressed[:-1, i]
        lifts = cycles(h[:, i])
        legs[name] = dict(
            lifts=lifts,
            lifts_per_s=lifts / (len(h) * 0.02),
            clearance_p96_mm=float(np.percentile(h[:, i], 96) * 1e3),
            p05_mm=float(np.percentile(h[:, i], 5) * 1e3),
            mean_patch_speed_mps=float(speed[pair, i].mean()) if pair.any() else None,
            active_intervals=int(pair.sum()),
            max_continuous_load_s=longest(pressed[:, i]) * 0.02,
        )
    result.update(
        feet=legs,
        all_clear_5mm_samples=int((h.min(1) > 0.005).sum()),
        all_clear_10mm_samples=int((h.min(1) > 0.010).sum()),
        base_height_sd_mm=float(np.std(heights[use]) * 1e3),
        vertical_speed_rms_mps=float(
            np.sqrt(np.mean((np.diff(heights[use]) / stride) ** 2))
        ),
    )
    if len(h) >= 150 and min(x["lifts"] for x in legs.values()) == 0:
        result["review"].append("missing_10mm_lift")
    return result


class FootAudit:
    def __init__(self):
        self.sim = MJRunner(robot_model())
        self.ids = np.array([self.sim.m.geom(n).id for n in LEGS])
        if not np.all(self.sim.m.geom_type[self.ids] == mj.mjtGeom.mjGEOM_SPHERE):
            raise ValueError("Expected four spherical Go2 feet")
        self.rad = self.sim.m.geom_size[self.ids, 0]

    def evaluate(self, path, route, record):
        data = path.read_bytes()
        channels = data.splitlines()[0].decode().split(",")
        a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        metadata = dict(
            trial=record["trial"],
            seed=record["seed"],
            status=record["status"],
            sha256=hashlib.sha256(data).hexdigest(),
            rows=len(a),
        )
        if (
            not np.isfinite(a).all()
            or abs(a[-1, 0] - record["elapsed_s"]) > 1.0e-4
            or not np.allclose(a[:, 0], np.arange(len(a)) * 0.02, rtol=0, atol=1.0e-5)
        ):
            raise ValueError("Invalid or incomplete pose times")
        if not all(s + "_N" in channels for s in LEGS):
            return dict(**metadata, **loads(a[:, 0], None))
        expected = [
            "t",
            "x",
            "y",
            "z",
            "qw",
            "qx",
            "qy",
            "qz",
            "along",
            "cross",
            "height",
            "vx_cmd",
            "vy_cmd",
            "wz_cmd",
            "FL_N",
            "FR_N",
            "RL_N",
            "RR_N",
        ] + ["j" + str(j) for j in range(12)]
        if (
            channels != expected
            or a.shape[1] != len(expected)
            or not np.allclose(np.linalg.norm(a[:, 4:8], axis=1), 1, atol=1e-5)
        ):
            raise ValueError("Unexpected pose data")
        if not np.allclose(a[:, 3] - a[:, 10], route[2], atol=0.0002, rtol=0):
            raise ValueError(
                "Foot clearance audit requires a flat plane at the recorded route height"
            )
        positions = np.empty((len(a), 4, 3))
        orientations = np.empty((len(a), 4, 3, 3))
        r = self.sim
        for j, row in enumerate(a):
            r.d.qpos[:7] = row[1:8]
            r.d.qpos[r.qid] = row[18:]
            mj.mj_fwdPosition(r.m, r.d)
            positions[j] = r.d.geom_xpos[self.ids]
            orientations[j] = r.d.geom_xmat[self.ids].reshape(4, 3, 3)
        return dict(
            **metadata,
            **metrics(
                a[:, 0],
                positions,
                orientations,
                self.rad,
                np.full(len(a), route[2]),
                a[:, 14:18],
                a[:, 10],
            ),
        )

    def batch(self, model, folder):
        digests = verified_input(model, require_route=True)
        info = json.loads((folder / "input.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        route = json.loads((model / "route.json").read_text())
        if (
            info["model_sha256"] != digests
            or route != summary["route_params"]
            or summary["control_hz"] != 50
        ):
            raise ValueError("Mismatch between model, trial and route")
        if "policy" in info and (
            info["policy"]["id"] != summary.get("policy_id")
            or info["policy"]["name"] != summary["policy"]
        ):
            raise ValueError("Mismatched policy in trial receipt")
        if [r["seed"] for r in summary["trials"]] != list(
            range(
                info.get("first_seed", 1701),
                info.get("first_seed", 1701) + info["requested_trials"],
            )
        ):
            raise ValueError("Incomplete or mixed trial seeds")
        result = []
        for k, record in enumerate(summary["trials"]):
            if record["trial"] != k:
                raise ValueError("Missing or reordered trial")
            result.append(self.evaluate(folder / f"trial_{k:02}.csv", route, record))
        return dict(
            schema="grec.gait/1",
            policy=summary["policy"],
            backend=summary["backend"],
            model_sha256=digests,
            route=route,
            trials=result,
            measured=sum(x["measured"] for x in result),
            review_seeds=[x["seed"] for x in result if x.get("review")],
            scope="50 Hz cruise samples from t >= 2 s to t < end - 0.35 s. MuJoCo foot normal force or PhysX calf vertical resultant over 2 N. Heights are kinematic sphere clearances against the route plane. Patch speed is estimated from successive loaded poses. Does not exclude shorter flight phases.",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new gait report")
    report = FootAudit().batch(a.model, a.trials)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(
        "GREC_GAIT",
        report["backend"],
        report["policy"],
        "measured",
        report["measured"],
        "review",
        report["review_seeds"],
    )


if __name__ == "__main__":
    main()
