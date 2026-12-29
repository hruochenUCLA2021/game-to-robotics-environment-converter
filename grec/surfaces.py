"""Optional, finite-thickness collision panels for open, non-heightfield surfaces.

A connected level mesh can include the ground, cliffs and overhead platforms in a
single component. A hull over that component would seal its free space.
"""

import numpy as np
from scipy.spatial import QhullError
from shapely import Polygon, union_all
from shapely.errors import GEOSException

from .convert import hull
from .layered import MAX_FACE_ERROR, convex_polygons

HALF_THICKNESS = 0.002
MAX_TRIANGLES = 12000
MAX_PANELS = 4096


def panel(points, normal, shift=0.0, *, depth=None, winding=1, align_front=False):
    if depth in ("auto", "local"):
        original = panel(
            points, normal, shift, winding=winding, align_front=align_front
        )
        if align_front and normal[2] * winding > 0.997:
            # Decide only after all exported solids are available. Never
            # assume an open surface has no lower passage underneath.
            original["_backing"] = panel(
                points, normal, shift, depth=20.0, winding=winding, align_front=True
            )
            if depth == "local":
                original["_section"] = (points, normal * winding)
        return original
    # Only a near-horizontal, upward front face can receive a backing below
    # its measured surface. This is opt-in because it can lower a ceiling.
    backed = depth is not None and normal[2] * winding > 0.997
    if backed:
        cloud = np.vstack([points, points - [0.0, 0.0, depth * 0.001]])
    elif align_front:
        cloud = np.vstack([points, points - 2 * HALF_THICKNESS * normal * winding])
    else:
        offset = normal * HALF_THICKNESS
        cloud = np.vstack([points - offset, points + offset])
    stats = {}
    g = hull(cloud, stats=stats)
    if stats["hull_volume_m3"] < 1e-10:
        raise ValueError("surface panel too small for a reliable solid")
    g.update(approximation="surface_prism_4mm", max_planar_shift_mm=float(shift) * 1000)
    if backed:
        g.update(approximation="backed_surface", depth_mm=float(depth))
    elif align_front:
        g.update(approximation="front_prism_4mm")
    return g


def planar_group(triangles, *, depth=None, winding=1, align_front=False):
    """Merge a coplanar patch only after checking planarity and projected area."""
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normal = cross.sum(axis=0)
    norm = np.linalg.norm(normal)
    if norm < 1e-10:
        raise ValueError("degenerate surface group")
    normal /= norm
    if ((cross @ normal) < 0.999999 * np.linalg.norm(cross, axis=1)).any():
        raise ValueError("nonparallel faces")
    cloud = triangles.reshape(-1, 3)
    origin = cloud.mean(axis=0)
    shift = np.max(abs((cloud - origin) @ normal))
    if shift > MAX_FACE_ERROR:
        raise ValueError("patch deviates from plane")
    axis = np.eye(3)[np.argmin(abs(normal))]
    u = np.cross(axis, normal)
    u /= np.linalg.norm(u)
    basis = np.column_stack([u, np.cross(normal, u)])
    polygons = [Polygon(t) for t in (triangles - origin) @ basis]
    outline = union_all(polygons)
    if not outline.is_valid or outline.is_empty or outline.geom_type != "Polygon":
        raise ValueError("ambiguous coplanar patch")
    if not np.isclose(
        outline.area, sum(p.area for p in polygons), rtol=1e-8, atol=1e-12
    ):
        raise ValueError("overlapping projected faces")
    pieces = convex_polygons(outline)
    if len(pieces) >= len(triangles):
        raise ValueError("no benefit from merging")
    return [
        panel(
            np.asarray(poly.exterior.coords)[:-1] @ basis.T + origin,
            normal,
            shift,
            depth=depth,
            winding=winding,
            align_front=align_front,
        )
        for poly in pieces
    ]


def panels(part, *, depth=None, winding=1, align_front=False, max_merge_mm=None):
    if len(part.faces) > MAX_TRIANGLES:
        raise ValueError(
            "open surface exceeds 12000 triangles. Subdivide it before export."
        )
    used = np.zeros(len(part.faces), bool)
    result = []
    for indices in part.facets:
        if len(indices) > 1500:
            continue
        try:
            pieces = planar_group(
                part.triangles[indices],
                depth=depth,
                winding=winding,
                align_front=align_front,
            )
        except (GEOSException, ValueError, QhullError):
            continue  # Emit the original triangles when a merge cannot be verified.
        if max_merge_mm is not None and any(
            p["max_planar_shift_mm"] > max_merge_mm for p in pieces
        ):
            # This facet is too curved. Unused faces fall through to the exact triangle loop.
            continue
        result.extend(pieces)
        used[indices] = True
    if len(result) + int((~used).sum()) > MAX_PANELS:
        raise ValueError(
            "open surface exceeds 4096 panels. Subdivide it before export."
        )
    for i in np.flatnonzero(~used):
        result.append(
            panel(
                part.triangles[i],
                part.face_normals[i],
                depth=depth,
                winding=winding,
                align_front=align_front,
            )
        )
    return result
