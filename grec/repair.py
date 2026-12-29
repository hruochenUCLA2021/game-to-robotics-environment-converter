"""Opt-in recovery of authored static collisions. No path labels or robot trajectories."""

import numpy as np
import trimesh
from scipy.spatial import QhullError

from . import terrain
from .scene import pose

AXIS_DRIFT = 0.00025
CLEARANCE_BELOW = 0.80
MAX_SHELL_FACES = 2048


def static_layer(snap, requested=1, *, explicit=False, invisible_walls=None):
    if invisible_walls == "ignore" and not explicit:
        # A discarded boundary on bit 1 must not hide the only usable floor on bit 2.
        from .walls import select

        snap, _ = select(snap, 2**32 - 1, mode="ignore")
    active = sorted(
        {
            int(c["layer"])
            for c in snap.doc["colliders"]
            if c["body"] == "StaticBody3D" and not c["disabled"] and c["layer"]
        }
    )
    mask = requested
    common = 2**32 - 1
    for authored in active:
        common &= authored
    if explicit or requested != 1:
        reason = "explicit"
    elif any(layer & requested for layer in active):
        reason = "default_present"
    elif len(active) == 1 and active[0].bit_count() == 1:
        reason = "sole_static_bit"
        mask = active[0]
    elif len(active) > 1 and common in active and common.bit_count() == 1:
        # Every active static object is selected. Trigger-only bits cannot
        # influence the choice. Require an authored singleton for this bit.
        reason = "common_authored_static_bit"
        mask = common
    else:
        reason = "ambiguous" if active else "empty"
    return dict(
        requested=requested,
        active=active,
        effective=mask,
        changed=mask != requested,
        reason=reason,
    )


def source_bounds(c, snap):
    from .convert import bounds, proxies

    if "points" in c:
        a, t = pose(c)
        v = snap.read(c["points"]) @ a.T + t
        if not len(v) or not np.isfinite(v).all():
            raise ValueError("unknown extent")
        return v.min(0), v.max(0)
    (prim,) = proxies(c, snap, "hull")
    return bounds(prim)


def clearance_guard(c, snap, mask, field):
    """Exclude intersections with other static geometry or a close lower deck."""
    from .convert import bounds, proxies

    low, high = bounds(field)
    clearance = None
    for other in snap.doc["colliders"]:
        if (
            other is c
            or other["disabled"]
            or other["body"] != "StaticBody3D"
            or not int(other["layer"]) & mask
        ):
            continue
        lo, hi = source_bounds(other, snap)
        if not np.all(
            np.minimum(hi[:2], high[:2]) - np.maximum(lo[:2], low[:2]) > 1.0e-7
        ):
            continue
        pieces = [(lo, hi)]
        if other.get("original") == "CSGShape3D" and hi[2] > low[2] - CLEARANCE_BELOW:
            # A contiguous staircase or courtyard can share one large AABB.
            # Refine the test only with an independently verified box cover.
            cover = proxies(other, snap, "surface", align_front=True)
            if cover and all(p["kind"] == "box" for p in cover):
                pieces = [bounds(p) for p in cover]
        for lo, hi in pieces:
            if not np.all(
                np.minimum(hi[:2], high[:2]) - np.maximum(lo[:2], low[:2]) > 1.0e-7
            ):
                continue
            if lo[2] > high[2] + 1.0e-6:
                continue
            gap = low[2] - hi[2]
            if gap < CLEARANCE_BELOW:
                raise ValueError(
                    "other static geometry could obstruct the terrain base"
                )
            clearance = min(clearance, gap) if clearance is not None else gap
    return clearance


def lattice(v, orientation):
    """Snap XY only after recovering a single-valued, fully tiled, matching diagonal."""
    if len(v) < 96 or not np.isfinite(v).all() or len(v) % 6:
        raise ValueError("not a complete triangulated grid")
    q = v.reshape(-1, 3, 3)
    normals = -orientation * np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    if np.any(normals[:, 2] <= 1e-10):
        raise ValueError("not consistently upward")
    grid = v.copy()
    for k in (0, 1):
        ax = terrain._regular_axis(v[:, k])
        if ax is None:
            raise ValueError("no regular XY axis")
        values, idx = ax
        grid[:, k] = values[idx]
    drift = np.max(np.abs(grid[:, :2] - v[:, :2]))
    if drift > AXIS_DRIFT:
        raise ValueError("XY drift over tolerance")
    field = terrain.identify(grid)
    if field is None:
        raise ValueError("incomplete or stacked grid")
    z = np.asarray(field["grid"])
    # All samples and cell diagonals have been verified. Bound worst-case vertical
    # interpolation change at common XY positions with the largest triangle slope.
    max_slope = np.max(np.linalg.norm(normals[:, :2], axis=1) / normals[:, 2])
    if np.sqrt(2) * max_slope * drift + 1e-5 > 0.0005:
        raise ValueError("terrain interpolation bound exceeds 0.5 mm")
    field.update(approximation="checked_grid")
    return field, dict(
        method="checked_grid",
        peak_xy_drift_mm=drift * 1000,
        grid_rows=z.shape[0],
        grid_columns=z.shape[1],
        top_bound_mm=(np.sqrt(2) * max_slope * drift + 1e-5) * 1000,
        maximum_fill_m=float(np.ptp(z)) + 0.1,
    )


def shell(v, orientation):
    """Inward panels follow the authored surface. The interior is not a solid fill."""
    from .surfaces import panels

    if len(v) > MAX_SHELL_FACES * 3 or len(v) % 3 or not np.isfinite(v).all():
        raise ValueError("outside shell budget")
    mesh = trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=True)
    if (
        len(mesh.faces) * 3 != len(v)
        or not mesh.is_watertight
        or not mesh.is_winding_consistent
    ):
        raise ValueError("not a consistently closed shell")
    if len(mesh.split(only_watertight=False, repair=False)) != 1:
        raise ValueError("multiple disconnected shells")
    if not mesh.volume * orientation < -1e-9 or mesh.edges_unique_length.min() < 0.012:
        raise ValueError("ambiguous winding or feature size")
    result = panels(mesh, winding=-orientation, align_front=True, max_merge_mm=0.1)
    if not result or max(p["max_planar_shift_mm"] for p in result) > 0.10:
        raise ValueError("excessive panel error")
    return result, dict(
        method="inward_shell",
        faces=len(mesh.faces),
        thickness_mm=4,
        panels=len(result),
        euler=int(mesh.euler_number),
    )


def recover(c, snap, layer, *, whole=False):
    """A refused proposal retains the original omission and reason in the export report."""
    try:
        if (
            c["body"] != "StaticBody3D"
            or c["kind"] != "ConcavePolygonShape3D"
            or c.get("backface_collision") is not False
            or c["disabled"]
            or not layer & int(c["layer"])
        ):
            raise ValueError("requires a selected one-sided static surface")
        a, t = pose(c)
        det = np.linalg.det(a)
        if abs(det) < 1.0e-10 or not np.isfinite(det):
            raise ValueError("invalid transform")
        v = snap.read(c["points"]) @ a.T + t
        orientation = float(np.sign(det))
        if c.get("original") == "CSGShape3D":
            pieces, info = shell(v, orientation)
        else:
            if snap.doc.get("warnings"):
                raise ValueError("unresolved snapshot warnings preclude a filled grid")
            field, info = lattice(v, orientation)
            if whole:
                info["clearance_under_base_m"] = clearance_guard(c, snap, layer, field)
                pieces = [field]
            else:
                from .thin_grid import tiles

                info["whole_grid_fill_m"] = info.pop("maximum_fill_m")
                pieces, details = tiles(field)
                info.update(details)
        return pieces, dict(status="proposed", **info)
    except (ValueError, QhullError) as exc:
        return [], dict(status="refused", reason=str(exc).splitlines()[0])
