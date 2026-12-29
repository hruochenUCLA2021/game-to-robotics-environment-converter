"""Exploratory second pass on failed or solid-filled static surface representations."""

import numpy as np
import trimesh
from scipy.spatial import QhullError
from shapely.errors import GEOSException

from .scene import pose


def cause(c, pieces, notes):
    if (
        c.get("kind") != "ConcavePolygonShape3D"
        or c.get("backface_collision") is not False
    ):
        return None
    if notes and any(
        r.get("reason") in ("convex_fill", "open_or_inconsistent") for r in notes
    ):
        return "unverified_volume"
    # A sphere can be wholly inside an originally hollow CSG wall or building.
    if c.get("original") == "CSGShape3D" and len(pieces) > 1:
        if any(p["kind"] == "box" and min(p["size"]) > 0.56 for p in pieces):
            return "agent_sized_interior"
    return None


def make_surface(c, snap, depth):
    from .surfaces import panels

    if c["kind"] != "ConcavePolygonShape3D" or c.get("backface_collision") is not False:
        raise ValueError("not a one-sided triangle source")
    a, t = pose(c)
    orientation = -np.sign(np.linalg.det(a))
    if not orientation:
        raise ValueError("singular transform")
    original = snap.read(c["points"]) @ a.T + t
    if not (
        3 <= len(original) <= 36000
        and len(original) % 3 == 0
        and np.isfinite(original).all()
    ):
        raise ValueError("surface outside the analysis budget")
    # Float noise on almost coincident vertices can create slivers narrower
    # than the model precision. Keep a measured bound and reject larger edits.
    keys = np.round(original, 5)
    _, idx, inv = np.unique(keys, axis=0, return_inverse=True, return_index=True)
    verts = original[idx]
    diff = np.linalg.norm(verts[inv] - original, axis=1)
    if diff.max() > 0.000020:
        raise ValueError("vertex weld over 20 micrometres")
    fs = inv.reshape(-1, 3)
    tri = verts[fs]
    area = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    keep = area > 1.0e-10
    if not keep.any():
        raise ValueError("no measurable faces")
    # Match cyclic rotations while keeping opposite windings distinct. For a
    # coincident reversed pair, preserve its two-sidedness with a centred sheet.
    raw = fs[keep]
    rotated = raw[
        np.arange(len(raw))[:, None],
        (np.argmin(raw, axis=1)[:, None] + np.arange(3)) % 3,
    ]
    oriented = np.unique(rotated, axis=0)
    _, ids, occurrences = np.unique(
        np.sort(oriented, axis=1), axis=0, return_index=True, return_counts=True
    )
    faces = oriented[ids]
    if np.any(occurrences > 2):
        raise ValueError("invalid winding multiplicity")
    # Preserve literal source winding, especially for open or disconnected sheets.
    pieces = []
    for count in (1, 2):
        chosen = faces[occurrences == count]
        if not len(chosen):
            continue
        m = trimesh.Trimesh(verts, chosen, process=False)
        pieces.extend(
            panels(
                m,
                depth=depth if count == 1 else None,
                winding=orientation,
                align_front=count == 1,
                max_merge_mm=0.1,
            )
        )
    if len(pieces) > 4096:
        raise ValueError("surface exceeds combined panel budget")
    if not pieces or max(p["max_planar_shift_mm"] for p in pieces) > 0.10:
        raise ValueError("insufficient local planarity")
    if any(min(np.linalg.svd(p["vertices"], compute_uv=False)) < 1e-6 for p in pieces):
        raise ValueError("ill-conditioned panel")
    return pieces, dict(
        status="proposed",
        method="preserve_surface",
        faces=len(faces),
        two_sided_faces=int((occurrences == 2).sum()),
        duplicate_faces=len(raw) - len(oriented),
        collapsed_faces=int((~keep).sum()),
        panels=len(pieces),
        max_weld_mm=float(diff.max()) * 1000,
    )


def recover_surface(c, snap, depth):
    try:
        return make_surface(c, snap, depth)
    except (ValueError, QhullError, GEOSException) as e:
        return [], dict(status="refused", reason=str(e).splitlines()[0])


def box_skin(g, depth=0.020):
    """Partition the inside of a shell into six nonoverlapping oriented slabs."""
    from scipy.spatial.transform import Rotation

    if (
        g["kind"] != "box"
        or not np.isfinite(depth)
        or depth <= 0
        or min(g["size"]) <= 2 * depth
    ):
        raise ValueError("invalid shell depth")
    rotation = Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
    remaining = np.array(g["size"], dtype=float)
    result = []
    # Put the most horizontal cap on first so the standing face is continuous.
    for axis in np.argsort(-abs(rotation[2]), kind="stable"):
        size = remaining.copy()
        size[axis] = depth
        step = rotation[:, axis] * (remaining[axis] - depth) * 0.5
        for sign in (-1.0, 1.0):
            result.append(
                dict(
                    g,
                    pos=g["pos"] + sign * step,
                    size=size.copy(),
                    depth_mm=depth * 1000,
                    approximation="hollow_csg",
                )
            )
        remaining[axis] -= 2 * depth
    return result
