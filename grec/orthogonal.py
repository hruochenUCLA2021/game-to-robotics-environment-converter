"""Cell decomposition for closed, axis-aligned surfaces with apertures.

No training, no re-voxelization at fixed pitch. Grid planes come from actual boundaries.
"""

import numpy as np
import trimesh


def solid_cells(points, triangles):
    """Classify interior points by solid angle, independent of global winding."""

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    def dot(u, v):
        return np.einsum("ijk,ijk->ij", u, v)

    inside = []
    for first in range(0, len(points), 96):
        q = points[first : first + 96]
        a, b, c = (triangles[None, :, k, :] - q[:, None, :] for k in range(3))
        la, lb, lc = norm(a), norm(b), norm(c)
        num = dot(a, np.cross(b, c))
        den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        winding = np.abs(np.arctan2(num, den).sum(1) / (2 * np.pi))
        if np.any(np.minimum(abs(winding - 1), winding) > 0.0001):
            raise ValueError("ambiguous open or overlapping CSG surface")
        inside.append(winding > 0.5)
    return np.concatenate(inside)


def boxes_for_surface(vertices, *, limit=18000):

    v = np.round(np.asarray(vertices, dtype=float), 5)
    m = trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=True)
    if not m.is_watertight or not m.is_winding_consistent:
        raise ValueError("requires watertight consistent surface")
    if not np.all(abs(m.face_normals).max(1) > 1 - 1.0e-10):
        raise ValueError("requires axis-aligned faces")
    xs, ys, zs = [np.unique(coord) for coord in m.vertices.T]
    return _boxes_on_grid(m, xs, ys, zs, limit)


def boxes_from_planes(vertices, *, limit=18000):
    """Use only supporting planes when rounding would break a valid CSG shell.

    Boolean operations can introduce short edges on the same plane. Rounding
    vertices before testing watertightness can collapse those edges. Preserve
    the original triangles for all topology, winding and volume tests.
    """
    v = np.asarray(vertices, dtype=float)
    m = trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=True)
    if not m.is_watertight or not m.is_winding_consistent:
        raise ValueError("requires an originally closed consistent surface")
    major = np.argmax(abs(m.face_normals), axis=1)
    if not np.all(abs(m.face_normals).max(axis=1) > 1 - 1e-10):
        raise ValueError("non-orthogonal CSG faces")
    axes = []
    for axis in range(3):
        coords = m.triangles[major == axis, :, axis]
        if not len(coords) or np.any(np.ptp(coords, axis=1) > 1e-5):
            raise ValueError("ambiguous CSG face plane")
        levels = np.unique(np.round(coords.mean(axis=1), 5))
        if len(levels) < 2:
            raise ValueError("collapsed CSG extent")
        axes.append(levels)
    return _boxes_on_grid(m, *axes, limit, check_area=True)


def _boxes_on_grid(m, xs, ys, zs, limit, *, check_area=False):
    from .convert import box
    from .support import rectangles

    shape = tuple(len(axis) - 1 for axis in [zs, ys, xs])
    if np.prod(shape) > limit or np.prod(shape) * len(m.faces) > 3.0e6:
        raise ValueError("CSG split exceeds budget")
    zz, yy, xx = np.meshgrid(
        *[(u[1:] + u[:-1]) / 2 for u in (zs, ys, xs)], indexing="ij"
    )
    centers = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    mask = solid_cells(centers, m.triangles).reshape(shape)
    if check_area:
        # Surface area catches a collapsed thin wall or a lost internal
        # doorway that a relative volume comparison alone could miss.
        widths = [np.diff(u) for u in (zs, ys, xs)]
        area = 0.0
        for axis in range(3):
            edges = np.diff(mask, axis=axis, prepend=False, append=False)
            first, second = [step for index, step in enumerate(widths) if index != axis]
            area += float((edges.sum(axis=axis) * np.outer(first, second)).sum())
        if not np.isclose(area, m.area, rtol=1e-5, atol=1e-6):
            raise ValueError("CSG boundary area mismatch")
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
            g["approximation"] = (
                "csg_support_planes_1e-5m" if check_area else "csg_axis_planes_1e-5m"
            )
            parts.append(g)
        runs = {r: runs.get(r, z) for r in sorted(rect)}
    if not parts or not np.isclose(
        sum(np.prod(g["size"]) for g in parts), abs(m.volume), atol=1.0e-6, rtol=2.0e-6
    ):
        raise ValueError("CSG volume mismatch")
    return parts


def imported_boxes(part, source_pose):
    """Use the collider's own axes, including a parent rotation or reflection.

    Distances stay in metres. Only return boxes when the original closed
    surface, the rounded surface and the box cover agree in volume.
    """
    from scipy.spatial.transform import Rotation

    from .convert import frame

    pose, _ = frame(*source_pose)
    basis = Rotation.from_quat(np.roll(pose["quat"], -1)).as_matrix()
    if not np.all(abs(part.face_normals @ basis).max(1) > 1 - 1.0e-10):
        raise ValueError("not orthogonal in source axes")
    local = (part.triangles.reshape(-1, 3) - pose["pos"]) @ basis
    boxes = boxes_for_surface(local)
    after = sum(np.prod(g["size"]) for g in boxes)
    if not np.isclose(after, abs(part.volume), rtol=1e-4, atol=1e-9):
        raise ValueError("volume differs after rounding")
    for g in boxes:
        g.update(
            pos=basis @ g["pos"] + pose["pos"],
            quat=pose["quat"],
            approximation="orthogonal_axis_planes_1e-5m",
        )
    return boxes
