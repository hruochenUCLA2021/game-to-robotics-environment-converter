"""Drive Go2 through three Sponza aisles and record a single continuous rollout.

MuJoCo simulation only. The outer loop follows a prescribed curve using simulator
pose. The learned inner loop controls the joints without a map or camera input.
"""

import argparse
import csv
import itertools
import json
import zipfile
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from grec.contacts import Monitor
from grec.go2 import Q0, ROOT
from grec.trials import basis
from research.deck_benchmark import actor_layers, verify_robot
from research.mj_walk import MJRunner, robot_model
from research.sponza_replay import digest

HIM_SHA = "d9945f85a39944aaf241a67f7d2b25a15326a0222d0e503aeb05a7f188430509"
WORLD_SHA = "6ea226920e1c01083506c6dd543434dc1477c671e7d0f552cb3bdc2d91736ff0"
RECORDING = ROOT / "evidence/sponza-tour.npz"
FLOOR = -0.02112101010974024
DT = 0.02


def resample(points, step):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    at = np.linspace(0, s[-1], round(s[-1] / step) + 1)
    return at, np.stack([np.interp(at, s, p) for p in points.T], axis=1)


class Course:
    """A smoothed centre line with three half turns, measured in metres."""

    def __init__(self):
        def arc(x, y1, y2, r):
            t = np.linspace(0.0, np.pi, 1000)
            return np.stack(
                [x + r * np.sin(t), (y1 + y2) / 2 + 0.5 * (y1 - y2) * np.cos(t)], axis=1
            )

        center, north, south = 0.20, 2.94, -2.47
        p = np.vstack(
            [
                [-7.40, center],
                arc(5.05, center, north, (north - center) / 2),
                arc(-4.97, north, south, -2.75),
                arc(5.05, south, center, (center - south) / 2),
                [-7.19, center],
            ]
        )
        _, p = resample(p, 0.005)
        p = gaussian_filter1d(p, 44, axis=0, mode="nearest")
        p[:150, 0] = np.linspace(-7.40, p[150, 0], 150, endpoint=False)
        p[-150:, 0] = np.linspace(p[-151, 0], -7.19, 151)[1:]
        self.s, self.p = resample(p, 0.01)
        self.length = self.s[-1]
        v = np.gradient(self.p, self.s, axis=0)
        self.a = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        self.k = np.gradient(self.a, self.s)

    def closest(self, xy, index):
        # The central aisle is traversed twice. Only consider local neighbours.
        i = max(0, index - 9)
        v = self.p[i : index + 25] - xy
        return i + np.argmin(np.sum(v * v, axis=1))


def read_him(path):
    """Read the known float tensors from the pinned file without executing model code."""
    if digest(path) != HIM_SHA:
        raise ValueError("Unrecognized HIMLoco checkpoint. See media/README.md")
    with zipfile.ZipFile(path) as z:

        def load(i, shape):
            a = np.frombuffer(z.read(f"policy/data/{i}"), dtype="<f4").reshape(shape)
            if not np.isfinite(a).all():
                raise ValueError("Invalid checkpoint data")
            return a

        def layers(dims, start):
            return [
                (load(start + i * 2, (b, a)), load(start + i * 2 + 1, (b,)))
                for i, (a, b) in enumerate(itertools.pairwise(dims))
            ]

        return layers([64, 512, 256, 128, 12], 0), layers([270, 128, 64, 19], 8)


def mlp(layers, x):
    x = np.asarray(x, dtype=np.float32)
    for i, (w, b) in enumerate(layers):
        x = w @ x + b
        if i < len(layers) - 1:
            x = np.maximum(0, x) + np.expm1(np.minimum(0, x))
    return x


class Controller:
    """Model-specific ordering, observation scales, neutral angles and PD gains."""

    def __init__(self, checkpoint):
        self.last = np.zeros(12)
        self.him = checkpoint is not None
        if self.him:
            self.layers, self.estimator = read_him(checkpoint)
            self.q = np.array(
                [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5]
            )
            self.order = np.array([0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11])
            self.inverse = np.argsort(self.order)
            self.gains = 40.0, 1.0
            self.scale = np.repeat([0.125, 0.25, 0.25], 4)
            self.history = np.zeros((6, 45), dtype="f")
        else:
            self.layers, _ = actor_layers("flat_policy_v6")
            self.q = Q0.copy()
            self.gains = 25.0, 0.5

    def target(self, w, g, cmd, q, dq):
        rel = q - self.q
        if self.him:
            x = np.concatenate(
                [
                    cmd * [2.0, 2.0, 0.25],
                    w * 0.25,
                    g,
                    rel[self.order],
                    dq[self.order] * 0.05,
                    self.last,
                ]
            )
            self.history[1:] = self.history[:-1]
            self.history[0] = x
            enc = mlp(self.estimator, self.history.ravel())
            enc[3:] /= max(np.linalg.norm(enc[3:]), 1e-12)
            self.last = mlp(self.layers, np.concatenate([x, enc]))
            return self.q + self.scale * self.last[self.inverse]
        self.last = mlp(self.layers, np.concatenate([w, g, cmd, rel, dq, self.last]))
        return self.q + 0.25 * self.last


def smooth(a, b, t):
    x = max(0.0, min(1.0, (t - a) / (b - a)))
    return x * x * (3 - 2 * x)


class Steering:
    def __init__(self, plan):
        self.plan = plan
        self.i = 0
        self.integral = 0.0
        self.cmd = np.zeros(3)
        self.finish = None

    def update(self, k, xy, yaw):
        t = k * DT
        plan = self.plan
        i = self.i = plan.closest(xy, self.i)
        end = len(plan.s) - 1
        progress = plan.s[i]
        a = plan.a[i]
        lateral = (xy - plan.p[i]) @ [-np.sin(a), np.cos(a)]
        err = np.arctan2(np.sin(a - yaw), np.cos(a - yaw))
        kappa = plan.k[min(i + 17, end)]
        curv = max(
            abs(plan.k[max(i - 16, 0)]), abs(kappa), abs(plan.k[min(i + 49, end)])
        )
        forward = (0.78 - 0.20 * smooth(0, 0.77, curv)) * smooth(0.28, 0.28 + 1.7, t)
        if progress > plan.length - 0.56:
            forward *= np.clip(
                np.sqrt(max(0.0, (plan.length - progress) / 0.56)), 0.0, 1.0
            )
        if t > 0.28 + 1:
            self.integral = np.clip(self.integral + lateral * DT, -0.28, 0.28)
        side = np.clip(
            -1.05 * lateral - 0.43 * self.integral + 0.024 - 0.27 * err, -0.23, 0.23
        )
        wz = np.clip(
            0.065 + 1.27 * forward * kappa + 2.3 * err - 0.9 * lateral, -1.1, 1.1
        )
        target = np.array([forward, side, wz])
        if i >= end - 8 and self.finish is None:
            self.finish = k
        if self.finish is not None or t < 0.28:
            target[:] = 0.0
        self.cmd = self.cmd + 0.16 * (target - self.cmd)
        return progress, lateral, err, self.cmd


def run(model, plan, checkpoint, seed):
    control = Controller(checkpoint)
    m = robot_model(model / "scene.xml")
    for name in ("FL", "FR", "RL", "RR"):
        m.geom(name).solref[0] = 0.010
        m.geom(name).solimp[:3] = [0.1, 0.99, 0.011]
    sim = MJRunner(m)
    d = sim.d
    rng = np.random.default_rng(seed)
    offset, dyaw = rng.uniform(-0.05, 0.05), rng.uniform(-0.026, 0.026)
    d.qpos[:3] = [*plan.p[0], FLOOR + (0.32 if control.him else 0.348)]
    d.qpos[1] += offset
    d.qpos[3:7] = [np.cos(dyaw / 2), 0, 0, np.sin(dyaw / 2)]
    d.qpos[sim.qid] = control.q
    mj.mj_forward(m, d)
    steer = Steering(plan)
    monitor = Monitor(sim)
    names = {
        g["id"]: g["source"] for g in json.loads((model / "shapes.json").read_text())
    }
    supports = {i for i in range(m.ngeom) if names.get(m.geom(i).name) == "support"}
    other = 0
    kp, kd = control.gains
    rows = []
    poses = [np.r_[d.qpos[:7], control.q]]
    status = "timeout"
    for k in range(8001):
        pos, quat, v, w, q, dq = sim.state()
        R = basis(quat)
        along, side, err, cmd = steer.update(k, pos[:2], np.arctan2(R[1, 0], R[0, 0]))
        if pos[2] - FLOOR < 0.15 or R[2, 2] < 0.55:
            status = "fall"
            break
        if abs(side) > 0.7 or abs(err) > 1.0:
            status = "off_route"
            break
        target = control.target(w, -R[2], cmd, q, dq)
        rows.append(np.r_[k * DT, pos, quat, along, side, err, cmd, q, R.T @ v, w, dq])
        for _ in range(sim.step_count):
            speed = d.qvel[sim.vid]
            tau = kp * (target - d.qpos[sim.qid]) - kd * speed
            d.ctrl[sim.act] = np.clip(
                tau,
                23.5 * np.clip(-1 - speed / 30, -1, 0),
                23.5 * np.clip(1 - speed / 30, 0, 1),
            )
            mj.mj_step(m, d)
            poses.append(np.r_[d.qpos[:7], d.qpos[sim.qid]])
            monitor.record()
            for c in d.contact:
                a, b = map(int, c.geom)
                bot, world = (a, b) if m.geom_bodyid[a] else (b, a)
                other += int(bot not in monitor.feet or world not in supports)
        if steer.finish is not None and k >= steer.finish + 70:
            status = "reached"
            break
    stats = monitor.summary()
    summary = metrics(np.asarray(rows), plan)
    summary.update(opposed_steps=stats["opposed_steps"], other_contacts=other)
    label = "himloco" if control.him else "eppl_v6"
    return (
        dict(policy=label, seed=seed, status=status, **summary),
        np.asarray(rows),
        np.asarray(poses),
    )


def metrics(a, plan):
    measured = a[(a[:, 0] > 3) & (a[:, 8] < plan.length - 0.7)]
    out = {
        "last_s": a[-1, 0],
        "travel_xy_m": np.linalg.norm(np.diff(a[:, 1:3], axis=0), axis=1).sum(),
        "peak_cross_m": abs(a[:, 9]).max(),
    }
    if len(measured) < 2:
        return dict(
            out,
            height_sd_mm=None,
            vz_world_rms_m_s=None,
            joint_acc_rms_rad_s2=None,
            roll_sd_deg=None,
            pitch_sd_deg=None,
        )
    rot = Rotation.from_quat(measured[:, [5, 6, 7, 4]])
    vertical = rot.apply(measured[:, 26:29])[:, 2]
    angles = rot.as_euler("xyz", degrees=True).std(axis=0)
    return dict(
        out,
        height_sd_mm=measured[:, 3].std() * 1000,
        vz_world_rms_m_s=np.sqrt(np.mean(vertical**2)),
        joint_acc_rms_rad_s2=np.sqrt(
            np.mean((np.diff(measured[:, 32:], axis=0) / DT) ** 2)
        ),
        roll_sd_deg=angles[0],
        pitch_sd_deg=angles[1],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", type=Path, required=True, help="Sponza single-floor model directory"
    )
    p.add_argument(
        "--him", type=Path, required=True, help="Pinned rl_sar HIMLoco checkpoint"
    )
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument(
        "--paired", action="store_true", help="Run both controllers for all ten starts"
    )
    args = p.parse_args()
    verify_robot()
    if digest(args.model / "scene.xml") != WORLD_SHA:
        p.error("Unexpected scene.xml. See media/README.md for the export command.")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = Course()
    with (args.out / "runs.csv").open("w", newline="") as f:
        writer = None
        for checkpoint in [args.him, None] if args.paired else [args.him]:
            for seed in range(1701, 1711 if args.paired else 1702):
                info, trace, poses = run(args.model, plan, checkpoint, seed)
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(info), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(
                    {
                        k: round(float(v), 7) if isinstance(v, float) else v
                        for k, v in info.items()
                    }
                )
                f.flush()
                print(
                    info["policy"],
                    seed,
                    info["status"],
                    len(trace),
                    "samples",
                    flush=True,
                )
                if checkpoint and seed == 1701:
                    np.savez_compressed(
                        args.out / "motion.npz", trace=trace, qpos=poses
                    )
                    with np.load(RECORDING, allow_pickle=False) as ref:
                        for key, x in [("trace", trace), ("qpos", poses)]:
                            y = ref[key]
                            if x.shape == y.shape:
                                print(
                                    key,
                                    "max abs error vs film",
                                    np.max(abs(x - y)),
                                    flush=True,
                                )
                            else:
                                print(
                                    key,
                                    "shape changed",
                                    x.shape,
                                    "vs",
                                    y.shape,
                                    flush=True,
                                )
                if info["status"] != "reached" and not args.paired:
                    raise RuntimeError("The selected controller missed this route")


if __name__ == "__main__":
    main()
