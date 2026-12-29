"""Check the start of an existing straight path against Godot and a static MJCF.

A suggestion is a separate command, never a change to the original trial. This
is a stance support screen for the study's Go2 configuration, not a controller.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .godot_query import GodotQuery, vertical
from .passage import digest, static_input
from .scene import write_json

# Projected FL, FR, RL, RR sphere centres at q0 in the Symmetry setup.
# Calibrated from the Menagerie model. The CI tests check the recorded sample.
FEET = np.array(
    [
        [0.17629183564546083, 0.17273065913835478],
        [0.17629183564546083, -0.17273065913835478],
        [-0.27227084516516753, 0.17176926109506055],
        [-0.27227084516516753, -0.17176926109506055],
    ]
)


def requests(route):
    if len(route) != 5 or not np.isfinite(route).all() or route[-1] < 2:
        raise ValueError("Supply a finite route at least 2 m long")
    x, y, z, yaw, distance = route
    theta = np.deg2rad(yaw)
    u = np.array([np.cos(theta), np.sin(theta)])
    side = np.array([-u[1], u[0]])
    offsets = np.arange(0.0, min(1.0, distance - 2.0) + 1.0e-10, 0.125)
    samples = []
    for shift in offsets:
        for dy in np.linspace(-0.12, 0.12, 5):
            for angle in theta + np.array([-0.045, 0.0, 0.045]):
                p = [x, y] + shift * u + dy * side
                c, s = np.cos(angle), np.sin(angle)
                samples.extend(p + FEET @ np.array([[c, s], [-s, c]]))
    centers = np.column_stack([samples, np.full(len(samples), z)])
    return offsets, u, vertical(centers, 0.18, -0.18)


def trace_mj(model, rays):
    m = mj.MjModel.from_xml_path(str(model / "scene.xml"))
    if m.nv:
        raise ValueError("Expected a static environment")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    down = np.array([0.0, 0.0, -1.0])
    return np.asarray([mj.mj_ray(m, d, p, down, None, 1, -1, None) for p in rays[:, 0]])


def assess(route, distances):
    shifts, forward, rays = requests(route)
    fits = np.ones((len(shifts), 15, 4), bool)
    counts = {}
    if not distances:
        raise ValueError("A native ray result is required")
    for name, d in distances.items():
        d = np.asarray(d, float)
        if d.shape != (len(rays),) or not np.isfinite(d).all():
            raise ValueError("Invalid ray batch")
        ok = (abs(0.18 - d) <= 0.035).reshape(len(shifts), 15, 4)
        counts[name] = ok.sum(1)
        fits &= ok
    possible = np.flatnonzero(fits.all(axis=(1, 2)))
    alt = None
    delta = None
    if len(possible):
        delta = float(shifts[possible[0]])
        alt = [
            *(np.asarray(route[:2]) + delta * forward),
            *route[2:4],
            route[4] - delta,
        ]
    return dict(
        original=route,
        first_valid_shift_m=delta,
        proposed=alt,
        original_supported=bool(fits[0].all()),
        locations_m=shifts,
        counts=counts,
        feet_order=["FL", "FR", "RL", "RR"],
        poses_per_location=15,
        tolerance_m=0.035,
        scope="Foot-centre support only. No body clearance or dynamic guarantee. Recheck the complete path and walk any new route separately.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, required=True, help="Imported, trusted Godot project"
    )
    parser.add_argument("--scene", required=True)
    parser.add_argument(
        "--model", type=Path, required=True, help="Verified static model directory"
    )
    parser.add_argument("--route", type=float, nargs=5, metavar=("X", "Y", "Z", "DEG", "M"))
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Use a new directory to preserve previous evidence")
    try:
        cfg, hashes, route, source = static_input(a.project, a.scene, a.model, a.route)
        _, _, rays = requests(route)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    wall_file = a.model / "ignored_walls.json" if "ignored_walls.json" in hashes else None
    sensor = GodotQuery(a.project, a.scene, a.out / "reference", cfg["layer"], 0, wall_file=wall_file)
    gd, _, _ = sensor.query(rays, "stance")
    mj_dist = trace_mj(a.model, rays)
    out = assess(route, dict(godot=gd, mujoco=mj_dist))
    out["wall_reference"] = "filtered_copy" if wall_file else "original"
    out.update(model_sha256=hashes, layer=cfg["layer"], scene=a.scene, entry_sha256=digest(source))
    write_json(a.out / "stance.json", out)
    print(
        json.dumps(
            dict(original_supported=out["original_supported"], suggestion=out["proposed"]),
            default=float,
        )
    )


if __name__ == "__main__":
    main()
