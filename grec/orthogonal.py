"""Exact cell decomposition for closed, axis-aligned CSG surfaces with apertures.

No training, no re-voxelization at fixed pitch. Grid planes come from actual boundaries.
"""

import numpy as np
import trimesh


def solid_cells(points, triangles):
    """Classify interior points by solid angle, independent of global winding."""
    inside = []
    for first in range(0, len(points), 96):
        q = points[first : first + 96]
        a, b, c = (triangles[None, :, k, :] - q[:, None, :] for k in range(3))
        norm = lambda v: np.linalg.norm(v, axis=-1)
        dot = lambda u, v: np.einsum("ijk,ijk->ij", u, v)
        la, lb, lc = norm(a), norm(b), norm(c)
        num = dot(a, np.cross(b, c))
        den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        winding = np.abs(np.arctan2(num, den).sum(1) / (2 * np.pi))
        if np.any(np.minimum(abs(winding - 1), winding) > 0.0001):
            raise ValueError("ambiguous open or overlapping CSG surface")
        inside.append(winding > 0.5)
    return np.concatenate(inside)


def boxes_for_surface(vertices, *, limit=18000):
    from .convert import box
    from .support import rectangles

    v = np.round(np.asarray(vertices, dtype=float), 5)
    m = trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=True)
    if not m.is_watertight or not m.is_winding_consistent:
        raise ValueError("requires watertight consistent surface")
    if not np.all(abs(m.face_normals).max(1) > 1 - 1.0e-10):
        raise ValueError("requires axis-aligned faces")
    xs, ys, zs = [np.unique(coord) for coord in m.vertices.T]
    shape = tuple(len(axis) - 1 for axis in [zs, ys, xs])
    if np.prod(shape) > limit or np.prod(shape) * len(m.faces) > 3.0e6:
        raise ValueError("CSG split exceeds budget")
    zz, yy, xx = np.meshgrid(
        *[(u[1:] + u[:-1]) / 2 for u in (zs, ys, xs)], indexing="ij"
    )
    centers = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    mask = solid_cells(centers, m.triangles).reshape(shape)
    parts = []
    runs = {}
    for z in range(len(zs)):
        rect = set(rectangles(mask[z])) if z < len(mask) else set()
        for key, k in runs.items():
            if key in rect:
                continue
            a, b, i, j = key
            lo = np.array([xs[a], ys[i], zs[k]])
            hi = np.array([xs[b], ys[j], zs[z]])
            g = box((lo + hi) / 2, hi - lo)
            g["approximation"] = "csg_axis_planes_1e-5m"
            parts.append(g)
        runs = {r: runs.get(r, z) for r in sorted(rect)}
    if not parts or not np.isclose(
        sum(np.prod(g["size"]) for g in parts), abs(m.volume), atol=1.0e-6, rtol=2.0e-6
    ):
        raise ValueError("CSG volume mismatch")
    return parts
