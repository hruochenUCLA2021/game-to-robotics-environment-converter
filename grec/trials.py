"""Identical task definition for MuJoCo and Isaac Sim. No teleport or policy updates mid-trial."""

from .go2 import DT, DECIMATION
from pathlib import Path
import numpy as np
import json, time, math

ROUTES = {
    "flat": (0.0, 0.0, 0.0, 0.0, 4.0),
    "door": (-1.9, 0.0, 0.0, 0.0, 3.8),
    "hall": (0.0, -86.50594, -6.4, 6.0, 16.0),
    "center": (0.0, -91.45, -6.4, 5.0, 16.0),
}
PROFILES = {}


def load_route(name, src):
    route = tuple(json.loads((Path(src) / "route.json").read_text()))
    if len(route) != 5 or not np.isfinite(route).all() or not 0 < route[-1] <= 200:
        raise ValueError("invalid route")
    ROUTES[name] = route
    PROFILES.pop(name, None)
    if (Path(src) / "profile.json").exists():
        prof = json.loads((Path(src) / "profile.json").read_text())
        PROFILES[name] = (np.array(prof["along"]), np.array(prof["height"]))


def basis(r):
    w, x, y, z = r / np.linalg.norm(r)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def initial(route, index):
    x, y, z, angle, goal = ROUTES[route]
    yaw = np.deg2rad(angle)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    v = np.array([-u[1], u[0]])
    rng = np.random.default_rng(1701 + index)
    offset, dyaw = rng.uniform(-0.12, 0.12), rng.uniform(-0.045, 0.045)
    return np.r_[np.array([x, y]) + offset * v, z + 0.34], yaw + dyaw, u, v


def run(sim, route, num, out, backend, resume=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    x, y, z, angle, goal = ROUTES[route]
    trials = []
    measure_contacts = getattr(sim, "measure_contacts", True)
    dt = float(sim.m.opt.timestep) if hasattr(sim, "m") else DT
    if resume and (out / "summary.json").exists():
        rec = json.loads((out / "summary.json").read_text())
        assert (
            rec["backend"] == backend
            and rec["route"] == route
            and rec["route_params"] == list(ROUTES[route])
        )
        assert rec["dt"] == dt and rec["policy"] == "flat_policy_v5"
        assert rec.get("contact_sampling", True) == measure_contacts
        trials = rec["trials"]
        for t, row in enumerate(trials):
            assert row["seed"] == 1701 + t and (out / f"trial_{t:02}.csv").is_file()
    for k in range(len(trials), num):
        p0, yaw, u, v = initial(route, k)
        sim.reset(p0.copy(), yaw)
        if getattr(sim, "monitor", None) is not None:
            sim.monitor.reset()
        trace = []
        status = "timeout"
        tstart = time.perf_counter()
        for i in range(int((goal / 0.4 + 3.0) / (DT * DECIMATION))):
            pos, r, *rest = sim.state()
            rot = basis(r)
            heading = math.atan2(rot[1, 0], rot[0, 0]) - math.radians(angle)
            heading = math.atan2(math.sin(heading), math.cos(heading))
            dist = pos[:2] - [x, y]
            along = dist @ u
            side = dist @ v
            # Ground height is used only to detect falls, never as an observation.
            ground = np.interp(along, *PROFILES[route]) if route in PROFILES else z
            h = pos[2] - ground
            cmd = np.array(
                [
                    0.78,
                    float(np.clip(-0.48 * side, -0.25, 0.25)),
                    float(np.clip(-1.6 * heading - 0.12 * side, -0.5, 0.5)),
                ]
            )
            if not measure_contacts:
                force = np.empty(0)
            elif i == 0:
                force = np.zeros(4)
            else:
                force = sim.contacts()
            trace.append(
                np.r_[i * DT * DECIMATION, pos, r, along, side, h, cmd, force, rest[2]]
            )
            if not np.all(np.isfinite(trace[-1])):
                status = "invalid"
                break
            if h < 0.15 or rot[2, 2] < 0.5:
                status = "fall"
                break
            if abs(side) > 1.0:
                status = "off_route"
                break
            if along >= goal:
                status = "reached"
                break
            sim.step(cmd)
        a = np.array(trace)
        seconds = time.perf_counter() - tstart
        np.savetxt(
            out / f"trial_{k:02}.csv",
            a,
            delimiter=",",
            fmt="%.8g",
            comments="",
            header="t,x,y,z,qw,qx,qy,qz,along,cross,height,vx_cmd,vy_cmd,wz_cmd,"
            + ("FL_N,FR_N,RL_N,RR_N," if measure_contacts else "")
            + ",".join("j" + str(j) for j in range(12)),
        )
        info = dict(
            trial=k,
            seed=k + 1701,
            status=status,
            elapsed_s=round(a[-1, 0], 3),
            along_m=round(a[-1, 8], 4),
            max_cross_m=round(np.abs(a[:, 9]).max(), 4),
            min_base_m=round(a[:, 10].min(), 4),
            rtf=round(a[-1, 0] / seconds, 2),
            contact_frames=(a[:, 14:18] > 2).sum(axis=0).tolist()
            if measure_contacts
            else None,
            avg_support_N=round(a[:, 14:18].sum(1).mean(), 2)
            if measure_contacts
            else None,
        )
        if getattr(sim, "monitor", None) is not None:
            info["diagnostic"] = sim.monitor.summary()
        print("GREC_TRIAL", backend, route, json.dumps(info), flush=True)
        trials.append(info)
        (out / "summary.json").write_text(
            json.dumps(
                dict(
                    backend=backend,
                    route=route,
                    route_params=ROUTES[route],
                    policy="flat_policy_v5",
                    dt=dt,
                    control_hz=50,
                    contact_sampling=measure_contacts,
                    trials=trials,
                ),
                indent=2,
            )
        )
    return trials
