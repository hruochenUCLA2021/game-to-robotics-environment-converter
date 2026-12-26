"""Screen a flat, straight route using independent source visuals, MJCF and body clearance."""

from pathlib import Path
import json
import numpy as np
import mujoco as mj
from .scene import Snapshot, raycast, write_json
from .clearance import envelope


def check_flat(snapshot, model, route, out=None):
    model = Path(model)
    out = Path(out) if out is not None else model
    out.mkdir(exist_ok=True, parents=True)
    x, y, z, angle, length = map(float, route)
    if not np.isfinite(route).all() or length <= 0 or length > 200:
        raise ValueError("Invalid straight line")
    theta = np.deg2rad(angle)
    axis = np.array([np.cos(theta), np.sin(theta)])
    side = np.array([-axis[1], axis[0]])
    s, j = np.meshgrid(
        np.linspace(0, length, int(np.ceil(length / 0.025)) + 1),
        np.linspace(-0.3, 0.3, 13),
        indexing="ij",
    )
    xy = np.array([x, y]) + s.reshape(-1, 1) * axis + j.reshape(-1, 1) * side
    pts = np.column_stack((xy, np.full(len(xy), z + 0.6)))
    shape = json.loads((model / "shapes.json").read_text())
    blocked, obstacles = envelope(xy[:, 0], xy[:, 1], np.full(len(pts), z), shape)
    m = mj.MjModel.from_xml_path(str(model / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    iv = np.empty(1, np.int32)
    v = np.array([0.0, 0.0, -1.0])
    cols = np.asarray([mj.mj_ray(m, d, p, v, None, 1, -1, iv) for p in pts])
    snap = snapshot if isinstance(snapshot, Snapshot) else Snapshot(snapshot)
    try:
        mesh, ends, names = snap.visual_mesh(
            (pts.min(0) - [0.2, 0.2, 1.2], pts.max(0) + [0.2, 0.2, 0.1])
        )
        visuals, _ = raycast(mesh, pts, v)
    except ValueError as exc:
        if str(exc) != "No visible geometry":
            raise
        visuals = np.full(len(pts), np.nan)
    stats = dict(
        route=list(route),
        n=len(pts),
        width_m=0.6,
        blocked=int(blocked.sum()),
        obstacles=obstacles,
    )
    for name, h in [("visual", visuals), ("mjcf", cols)]:
        ok = np.isfinite(h) & (h > 0)
        stats[name] = dict(
            missing=int((~ok).sum()),
            off_3cm=int((abs(h[ok] - 0.6) > 0.03).sum()),
            p95_mm=float(np.percentile(abs(h[ok] - 0.6), 95) * 1000)
            if ok.any()
            else None,
        )
    good = (cols > 0) & np.isfinite(visuals) & (visuals > 0)
    stats["p95_delta_mm"] = (
        float(np.percentile(abs(visuals[good] - cols[good]), 95) * 1000)
        if good.any()
        else None
    )
    stats["eligible"] = bool(
        length >= 3
        and good.all()
        and not blocked.any()
        and np.max(abs(cols - 0.6)) <= 0.03
        and np.max(abs(visuals - 0.6)) <= 0.03
    )
    np.savez_compressed(
        out / "samples.npz",
        s=s,
        offset=j,
        visual=(0.6 - visuals).reshape(s.shape),
        physics=np.where(cols >= 0, 0.6 - cols, np.nan).reshape(s.shape),
        blocked=blocked.reshape(s.shape),
    )
    write_json(out / "route_check.json", stats)
    if stats["eligible"]:
        write_json(out / "route.json", list(route))
    return stats
