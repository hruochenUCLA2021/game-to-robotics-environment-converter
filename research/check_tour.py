"""Compare Sponza render geometry with the exported world under the recorded feet."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from grec.go2 import NAMES
from grec.scene import Snapshot, raycast
from research.deck_benchmark import verify_robot
from research.mj_walk import robot_model
from research.sponza_tour import RECORDING
from research.tour_replay import validate


def probes(qpos):
    robot = robot_model()
    d = mj.MjData(robot)
    joints = [robot.joint(n).qposadr[0] for n in NAMES]
    feet = [robot.geom(k).id for k in ("FL", "FR", "RL", "RR")]
    parts = np.flatnonzero(robot.geom_group == 2)
    corners = np.array(
        [
            [0.29, 0.05, 0.035],
            [0.29, -0.05, -0.045],
            [-0.22, -0.06, 0.035],
            [-0.22, 0.06, -0.045],
        ]
    )
    steps = []
    body = []
    # Sample the start of each 5 ms interval, leaving out the terminal state.
    for i, pose in enumerate(qpos[:-1]):
        d.qpos[:7] = pose[:7]
        d.qpos[joints] = pose[7:]
        mj.mj_fwdPosition(robot, d)
        steps.append(d.geom_xpos[feet])
        if i % 4 == 0:
            body.append(
                np.vstack(
                    [
                        pose[:3],
                        d.geom_xpos[parts],
                        pose[None, :3] + corners @ d.xmat[1].reshape(3, 3).T,
                    ]
                )
            )
    return np.array(steps).reshape(-1, 3), np.array(body)


def check(world, source, recording=RECORDING):
    with np.load(recording, allow_pickle=False) as data:
        trace, poses, camera = (data[k] for k in ("trace", "qpos", "camera"))
    validate(trace, poses, camera)
    points, body = probes(poses)
    mesh = Snapshot(source).visual_mesh()[0]
    m = mj.MjModel.from_xml_path(str(world / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    origins = points.copy()
    origins[:, 2] = 0.24
    down = np.array([0.0, 0.0, -1.0])
    visual, _ = raycast(mesh, origins, down)
    physics = np.array(
        [mj.mj_ray(m, d, o, down, None, True, -1, None) for o in origins]
    )
    valid = (physics >= 0) & np.isfinite(visual)
    if not valid.any():
        raise ValueError("No paired floor hits")
    # Both distances run downwards from the same world-space point.
    delta = (physics[valid] - visual[valid]) * 1000
    eye = np.broadcast_to(camera[:, None, :3], body.shape).reshape(-1, 3)
    rays = body.reshape(-1, 3) - eye
    distance = np.linalg.norm(rays, axis=1)
    hit, _ = raycast(mesh, eye, rays / distance[:, None])
    blocked = (hit > 0) & (hit < distance - 0.047)
    return {
        "frames": len(trace),
        "physics_intervals": len(poses) - 1,
        "foot_xy_probes": len(origins),
        "origin_z_m": 0.24,
        "missing_art": int(np.count_nonzero(~np.isfinite(visual))),
        "missing_mjcf": int(np.count_nonzero(physics < 0)),
        "art_minus_mjcf_mm": {
            "median": round(float(np.median(delta)), 5),
            "p95_absolute": round(float(np.percentile(abs(delta), 95)), 5),
            "max_absolute": round(float(np.max(abs(delta))), 5),
            "over_30mm": int(np.count_nonzero(abs(delta) > 30)),
        },
        "view_rays": len(hit),
        "view_margin_m": 0.047,
        "obstructed_view_rays": int(blocked.sum()),
        "frames_with_obstruction": int(
            blocked.reshape(len(trace), -1).any(axis=1).sum()
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    verify_robot()
    report = check(args.model, args.source)
    result = json.dumps(report, indent=2)
    print(result)
    args.out.write_text(result + "\n")
