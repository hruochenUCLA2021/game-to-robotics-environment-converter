"""Screen a flat, straight route using independent source visuals, MJCF and body clearance."""

import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from .areas import trigger_visuals
from .clearance import envelope
from .scene import NoVisibleGeometry, Snapshot, raycast, write_json
from .verification import model_digests


def visual_support(snap, pts, direction):
    """Measure the full scene first, then re-cast only rays intercepted by triggers."""
    region = (pts.min(0) - [0.2, 0.2, 1.2], pts.max(0) + [0.2, 0.2, 0.1])
    ignored = trigger_visuals(snap)
    hits = Counter()
    raw_mismatch = Counter()
    affected = np.zeros(len(pts), dtype=bool)
    raw = np.full(len(pts), np.nan)
    support = raw.copy()
    try:
        mesh, ends, paths = snap.visual_mesh(region)
        raw, faces = raycast(mesh, pts, direction)
        support = raw.copy()
        owners = np.searchsorted(ends, faces, side="right")
        raw_mismatch.update(
            paths[i] for i in owners[(faces >= 0) & (abs(raw - 0.6) > 0.03)]
        )
        if ignored:
            is_trigger = np.array([path in ignored for path in paths])
            affected = (faces >= 0) & is_trigger[owners]
            hits.update(paths[i] for i in owners[affected])
        if affected.any():
            # A trigger over a gap must give a miss, never artificial support.
            support[affected] = np.nan
            underneath, _, _ = snap.visual_mesh(region, exclude=ignored)
            support[affected], _ = raycast(underneath, pts[affected], direction)
    except NoVisibleGeometry:
        pass  # Missing raw/support distances remain NaN and fail the screen.
    return raw, support, affected, dict(hits), dict(raw_mismatch)


def check_flat(snapshot, model, route, out=None, *, reference=None, task=None):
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
    cols = np.empty(len(pts))
    contact_ids = np.full(len(pts), -1, dtype=int)
    for index, p in enumerate(pts):
        cols[index] = mj.mj_ray(m, d, p, v, None, 1, -1, iv)
        if cols[index] >= 0:
            contact_ids[index] = iv[0]
    supports = {
        m.geom(int(gid)).name: int(n)
        for gid, n in zip(*np.unique(contact_ids[contact_ids >= 0], return_counts=True))
    }
    thin = [
        dict(id=g["id"], path=g["path"], samples=supports[g["id"]])
        for g in shape
        if g["id"] in supports
        and g.get("approximation")
        in ("front_prism_4mm", "surface_prism_4mm", "thin_prism_4mm")
    ]
    snap = snapshot if isinstance(snapshot, Snapshot) else Snapshot(snapshot)
    visuals, support, affected, hit_paths, raw_mismatch = visual_support(snap, pts, v)
    stats = dict(
        model_sha256=model_digests(model),
        route=list(route),
        n=len(pts),
        width_m=0.6,
        blocked=int(blocked.sum()),
        obstacles=obstacles,
        mjcf_support_ids=supports,
        thin_supports=thin,
        trigger_hits=hit_paths,
        visual_mismatch_sources=raw_mismatch,
        route_source="godot" if reference is not None else "visual",
    )
    readings = [("visual", visuals), ("support_visual", support), ("mjcf", cols)]
    extra = {}
    sidecar = model / "usd_meshes.json"
    if sidecar.is_file():
        from .source_mesh import route_support

        meshes = json.loads(sidecar.read_text())
        if meshes:
            surface, obstructions, diagnostic = route_support(
                meshes, m, d, pts, s.shape[1]
            )
            readings.append(("usd_geometry", surface))
            extra["usd_geometry"] = np.where(
                surface >= 0, 0.6 - surface, np.nan
            ).reshape(s.shape)
            extra["usd_overhead"] = obstructions.reshape(s.shape)
            stats["usd_source_check"] = diagnostic
    if reference is not None:
        measured, overhead, report = reference.route(pts, s.shape[1])
        readings.append(("godot", measured))
        good = (measured > 0) & (cols > 0)
        residual = abs(measured[good] - cols[good])
        report.update(
            off_3cm=int((residual > 0.03).sum()),
            max_delta_mm=float(residual.max() * 1000) if len(residual) else None,
        )
        stats["source_comparison"] = report
        extra["godot"] = np.where(measured >= 0, 0.6 - measured, np.nan).reshape(
            s.shape
        )
        extra["godot_overhead"] = overhead.reshape(s.shape)
    for name, h in readings:
        ok = np.isfinite(h) & (h > 0)
        stats[name] = dict(
            missing=int((~ok).sum()),
            off_3cm=int((abs(h[ok] - 0.6) > 0.03).sum()),
            p95_mm=float(np.percentile(abs(h[ok] - 0.6), 95) * 1000)
            if ok.any()
            else None,
        )
    for key, distances in (
        ("p95_delta_mm", visuals),
        ("support_p95_delta_mm", support),
    ):
        good = (cols > 0) & np.isfinite(distances) & (distances > 0)
        stats[key] = (
            float(np.percentile(abs(distances[good] - cols[good]), 95) * 1000)
            if good.any()
            else None
        )
    rejected = []
    if task is not None:
        stats["area_task"], task_reasons = task.check(route, s[:, 0])
        rejected.extend(task_reasons)
    if length < 3:
        rejected.append("length_under_3m")
    if blocked.any():
        rejected.append("body_obstructed")
    if not blocked.any() and (model / "ignored_walls.json").is_file():
        from .walls import solid_interiors

        centers = pts.reshape(*s.shape, 3)[:, s.shape[1] // 2] - [0, 0, 0.24]
        stats["closed_csg_interiors"] = solid_interiors(snap, shape, centers)
        if stats["closed_csg_interiors"]:
            rejected.append("inside_closed_csg")
    stats["visual_support_ok"] = not any(
        stats["support_visual"][k] for k in ("missing", "off_3cm")
    )
    if reference is not None:
        if report["upward_hits"] or report["horizontal_hits"]:
            rejected.append("godot_body_obstructed")
        if report["off_3cm"]:
            rejected.append("godot_mjcf_off_3cm")
    channels = ["mjcf", "support_visual" if reference is None else "godot"]
    if "usd_source_check" in stats:
        channels.append("usd_geometry")
        if diagnostic["upward_hits"] or diagnostic["horizontal_hits"]:
            rejected.append("usd_source_body_obstructed")
    for channel in channels:
        if stats[channel]["missing"]:
            rejected.append(channel + "_missing")
        if stats[channel]["off_3cm"]:
            rejected.append(channel + "_off_3cm")
    stats["reasons"] = rejected
    stats["eligible"] = not rejected
    np.savez_compressed(
        out / "samples.npz",
        s=s,
        offset=j,
        visual=(0.6 - visuals).reshape(s.shape),
        support_visual=(0.6 - support).reshape(s.shape),
        trigger_mask=affected.reshape(s.shape),
        physics=np.where(cols >= 0, 0.6 - cols, np.nan).reshape(s.shape),
        blocked=blocked.reshape(s.shape),
        **extra,
    )
    target = out / "route.json"
    previous = out / "route_check.json"
    owned = False
    if target.is_symlink() or previous.is_symlink():
        raise FileExistsError("Use a fresh directory without linked route records.")
    if target.is_file() and previous.is_file():
        try:
            prior = json.loads(previous.read_text())
            owned = (
                isinstance(prior, dict)
                and prior.get("eligible") is True
                and (json.loads(target.read_text()) == prior.get("route"))
            )
        except (UnicodeError, json.JSONDecodeError):
            pass
    write_json(previous, stats)
    if stats["eligible"]:
        if not target.exists() or owned:
            write_json(target, list(route))
        elif json.loads(target.read_text()) != list(route):
            raise FileExistsError(
                "Keeping an unrelated route.json. Use a new output folder."
            )
    elif owned:
        # Remove only the exact line generated by a previous successful check.
        target.unlink()
    return stats
