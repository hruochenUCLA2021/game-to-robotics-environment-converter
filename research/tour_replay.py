"""Rebuild all 33 Go2 part transforms from the tour's recorded joint and base poses."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from grec.go2 import NAMES
from research.deck_benchmark import verify_robot
from research.mj_walk import robot_model
from research.sponza_replay import B, export_parts
from research.sponza_tour import RECORDING


def validate(trace, qpos, camera):
    n = len(trace)
    if (
        trace.shape != (n, 44)
        or qpos.shape != (4 * n + 1, 19)
        or camera.shape != (n, 7)
    ):
        raise ValueError("Motion length or columns differ from the tour camera path")
    if not all(np.isfinite(x).all() for x in (trace, qpos, camera)):
        raise ValueError("Non-finite value in the recording")
    if not np.allclose(trace[:, 0], np.arange(n) / 50, atol=1e-10, rtol=0):
        raise ValueError("Expected a continuous 50 Hz motion record")
    if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-9, rtol=0):
        raise ValueError("Invalid body quaternion")
    if not np.array_equal(
        qpos[:-1:4], np.column_stack([trace[:, 1:8], trace[:, 14:26]])
    ):
        raise ValueError("Physics substeps differ from the recorded 50 Hz poses")


def prepare(qpos, cam, folder):
    # Only the camera rail is interpolated. Use all 200 Hz robot states directly.
    view = CubicSpline(np.arange(len(cam)) * 4, cam, axis=0)(np.arange(len(qpos)))
    view[:, :3] = view[:, :3] @ B.T
    view[:, 3:6] = view[:, 3:6] @ B.T
    m = robot_model()
    d = mj.MjData(m)
    ids = [m.joint(n).qposadr[0] for n in NAMES]
    geoms, names, _ = export_parts(m, folder)
    body = np.empty((len(qpos), len(geoms), 7))
    for i, q in enumerate(qpos):
        d.qpos[:7] = q[:7]
        d.qpos[ids] = q[7:]
        mj.mj_fwdPosition(m, d)
        body[i, :, :3] = d.geom_xpos[geoms] @ B.T
        body[i, :, 3:] = Rotation.from_matrix(
            B @ d.geom_xmat[geoms].reshape(-1, 3, 3) @ B.T
        ).as_quat()
    yaw = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).as_euler("xyz")[:, 2]
    mats = np.column_stack(
        [view, qpos[:, :3] @ B.T, yaw, body.reshape(len(qpos), -1)]
    ).astype("<f4")
    if not np.isfinite(mats).all():
        raise ValueError("Invalid transforms")
    meta = {"links": names, "fps": 50, "count": len(cam), "stride": mats.shape[1]}
    (folder / "info.json").write_text(json.dumps(meta))
    mats.tofile(folder / "frames.bin")
    print(
        len(cam),
        "frames at 50 Hz,",
        len(qpos),
        "physics samples,",
        len(geoms),
        "visual parts",
    )


def follow_progress(previous, camera, current):
    """Move only the camera along the original rail with a new time law."""
    from scipy.ndimage import gaussian_filter1d

    def monotone(trace):
        # Logged arc lengths are quantized to the nearest centimetre. Keep
        # time strictly ordered through the initial hold and final deceleration.
        distance = np.maximum.accumulate(trace[:, 8])
        if (
            len(distance) < 3
            or not np.isfinite(distance).all()
            or distance[-1] - distance[0] < 1
        ):
            raise ValueError("Expected a complete tour")
        filtered = gaussian_filter1d(distance, 12, mode="nearest")
        phase = (filtered - filtered[0]) / (filtered[-1] - filtered[0])
        return phase + 0.035 * np.linspace(0, 1, len(trace))

    if abs(previous[-1, 8] - current[-1, 8]) > 0.2:
        raise ValueError("Expected the same completed Sponza course")
    t = np.interp(monotone(current), monotone(previous), np.arange(len(previous)))
    t = gaussian_filter1d(t, 7, mode="nearest")
    return CubicSpline(np.arange(len(previous)), camera, axis=0)(t)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, required=True, help="Fresh directory for the Godot rig"
    )
    p.add_argument(
        "--motion",
        type=Path,
        default=RECORDING,
        help="Use a rerun with the same duration",
    )
    p.add_argument(
        "--follow-progress",
        action="store_true",
        help="Follow a complete new run along the recorded camera rail",
    )
    args = p.parse_args()
    verify_robot()
    with np.load(RECORDING, allow_pickle=False) as f:
        camera = f["camera"]
        previous = f["trace"]
    with np.load(args.motion, allow_pickle=False) as f:
        qpos, trace = f["qpos"], f["trace"]
    if args.follow_progress:
        camera = follow_progress(previous, camera, trace)
    validate(trace, qpos, camera)
    args.out.mkdir(parents=True, exist_ok=False)
    prepare(qpos, camera, args.out)


if __name__ == "__main__":
    main()
