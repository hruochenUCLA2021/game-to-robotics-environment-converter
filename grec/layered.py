"""Bounded convex covers for closed meshes built from aligned cross sections.

Avoid cutting a broad top face into a grid of contacts. Accept a band only if
its original side triangles bound a convex slab or a constant extruded outline.
An unsupported shape is reported by the caller instead of forcing a split.
"""

from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from shapely import (
    GeometryCollection,
    MultiLineString,
    build_area,
    constrained_delaunay_triangles,
    union_all,
)
from shapely.errors import GEOSException

from .scene import C

MAX_PARTS = 96
MAX_PLANES = 64
MIN_VOLUME = 1e-8
# Same length budget as the serialization audit. Applied to every side face.
MAX_FACE_ERROR = 0.0005


def convex_polygons(area):
    """Join adjacent constrained triangles only where the union remains convex."""
    pieces = list(constrained_delaunay_triangles(area).geoms)
    if not 0 < len(pieces) <= 1500:
        raise ValueError("outline exceeds triangulation budget")
    neighbors = defaultdict(list)
    for i, p in enumerate(pieces):
        vertices = list(p.exterior.coords)
        for a, b in zip(vertices, vertices[1:]):
            neighbors[tuple(sorted((a, b)))].append(i)
    edges = []
    for (a, b), pair in neighbors.items():
        if len(pair) == 2:
            edges.append((-sum((x - y) ** 2 for x, y in zip(a, b)), *pair))
    parents = list(range(len(pieces)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for _, i, j in sorted(edges):
        i, j = root(i), root(j)
        if i == j:
            continue
        p, q = pieces[i], pieces[j]
        combined = GeometryCollection([p, q]).convex_hull
        if np.isclose(combined.area, p.area + q.area, rtol=1e-11, atol=1e-14):
            parents[j] = i
            pieces[i] = combined
    result = [p for i, p in enumerate(pieces) if root(i) == i]
    if len(result) > MAX_PARTS:
        raise ValueError("too many convex parts in outline")
    delta = union_all(result).symmetric_difference(area).area
    if delta > 1e-9 * area.area or not np.isclose(
        sum(p.area for p in result), area.area, rtol=1e-9, atol=1e-12
    ):
        raise ValueError("convex cover changes outline")
    return result


def extruded(triangles, z0, z1, volume):
    """Match the lower and upper edge loops, including cut-outs."""
    if len(triangles) > 3100:
        raise ValueError("extrusion exceeds edge budget")
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    if (abs(cross[:, 2]) > 1e-8 * np.linalg.norm(cross, axis=1)).any():
        raise ValueError("sloped nonconvex sides")
    edges = defaultdict(list)
    for tri in triangles:
        at = tri[:, 2] == z0
        pair = tri[at if at.sum() == 2 else ~at]
        a, b = sorted(tuple(p) for p in np.round(pair[:, :2], 7))
        if a == b:
            raise ValueError("degenerate outline edge")
        edges[float(pair[0, 2])].append((a, b))
    base = edges[z0]
    if sorted(base) != sorted(edges[z1]) or len(set(base)) != len(base):
        raise ValueError("upper and lower contours differ")
    if set(Counter(p for edge in base for p in edge).values()) != {2}:
        raise ValueError("outline is not a union of closed loops")
    lines = MultiLineString(base)
    if not lines.is_simple:
        raise ValueError("self-intersecting outline")
    shape = build_area(lines)
    if (
        shape.is_empty
        or not shape.is_valid
        or not np.isclose(shape.area * (z1 - z0), volume, rtol=1e-5, atol=1e-10)
    ):
        raise ValueError("extrusion volume mismatch")
    for poly in convex_polygons(shape):
        xy = np.asarray(poly.exterior.coords)[:-1]
        yield np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in (z0, z1)])


def convex_slab(sides, vol):
    """Bound convex fill by volume and require each source triangle near one supporting plane."""
    vertices = np.unique(sides.reshape(-1, 3), axis=0)
    h = ConvexHull(vertices)
    if not np.isclose(h.volume, vol, rtol=3e-6, atol=1e-10):
        return None
    if len(sides) * len(h.equations) > 3_000_000:
        raise ValueError("face verification exceeds budget")
    planes = h.equations
    for j in range(0, len(sides), 128):
        d = sides[j : j + 128] @ planes[:, :3].T + planes[:, 3]
        if (d.min(axis=1).max(axis=1) < -MAX_FACE_ERROR).any():
            return None
    return vertices[h.vertices]


def bands(vertices, faces, source_volume):
    z, ids = np.unique(np.round(vertices[:, 2], 5), return_inverse=True)
    if not 2 <= len(z) <= MAX_PLANES:
        raise ValueError("outside layer budget")
    levels = ids[faces]
    if (np.ptp(levels, axis=1) > 1).any():
        raise ValueError("some side triangles span intermediate levels")
    # Preserve measured heights. Quantisation only groups coincident planes.
    z = np.bincount(ids, weights=vertices[:, 2]) / np.bincount(ids)
    if np.max(abs(vertices[:, 2] - z[ids])) > 5e-6:
        raise ValueError("layer grouping moves a vertex")
    triangles = vertices[faces].copy()
    triangles[:, :, 2] = z[levels]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    # Apply the divergence theorem with F=(x/2,y/2,0). Horizontal caps
    # contribute zero, even when the layer is open at either end.
    flux = np.sum(cross[:, :2] * triangles.mean(axis=1)[:, :2], axis=1) * 0.25
    lo, hi = levels.min(axis=1), levels.max(axis=1)
    side = lo != hi
    groups = [(lo == i) & side for i in range(len(z) - 1)]
    volumes = np.array([flux[mask].sum() for mask in groups]) * np.sign(source_volume)
    if (volumes < MIN_VOLUME).any() or not np.isclose(
        sum(volumes), abs(source_volume), rtol=1e-5, atol=1e-10
    ):
        raise ValueError("inconsistent side volumes")

    i = 0
    while i < len(groups):
        # Grow the uninterrupted convex run, using volume to
        # reject candidates before checking the full triangle/plane residual.
        best = None
        for j in range(i + 1, len(groups) + 1):
            selected = side & (lo >= i) & (hi <= j)
            current = convex_slab(triangles[selected], float(volumes[i:j].sum()))
            if current is None:
                break
            best = (j, current)
        if best is None:
            yield from extruded(triangles[groups[i]], z[i], z[i + 1], volumes[i])
            i += 1
        else:
            i, cloud = best
            yield cloud


def decompose(part, source_pose):
    from .convert import frame, hull

    if (
        not part.is_watertight
        or not part.is_winding_consistent
        or len(part.faces) > 20000
    ):
        raise ValueError("expected a small closed, consistently wound surface")
    p, _ = frame(*source_pose)
    rotation = Rotation.from_quat(np.roll(p["quat"], -1)).as_matrix() @ C.T
    origin = part.bounds.mean(axis=0)
    errors = []
    for axis in (2, 1, 0):
        basis = np.roll(rotation, 2 - axis, axis=1)
        try:
            out = []
            volume = 0.0
            for cloud in bands(
                (part.vertices - origin) @ basis, part.faces, part.volume
            ):
                if len(out) >= MAX_PARTS:
                    raise ValueError("piece budget exceeded")
                stats = {}
                g = hull(cloud @ basis.T + origin, stats=stats)
                if stats["hull_volume_m3"] < MIN_VOLUME:
                    raise ValueError("tiny part")
                volume += stats["hull_volume_m3"]
                g.update(approximation="layered_convex", local_axis=axis)
                out.append(g)
            if not out or not np.isclose(
                volume, abs(part.volume), rtol=1e-5, atol=1e-10
            ):
                raise ValueError("output volume mismatch")
            return out
        except (QhullError, GEOSException, ValueError) as exc:
            errors.append(str(exc).splitlines()[0])
    raise ValueError(" / ".join(dict.fromkeys(errors)))


def section_prisms(triangles):
    """Exact interval sections of piecewise-constant extrusions.

    Adjacent planar sides can be triangulated across several end planes.
    A section is only valid if *every* non-cap plane contains the sweep
    direction. There can be no interpolated slope between sample planes.
    """
    heights = np.unique(np.round(triangles[:, :, 2], 5))
    if not 2 <= len(heights) <= MAX_PLANES:
        raise ValueError("section plane budget exceeded")
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    size = np.linalg.norm(cross, axis=1)
    if (size < 1e-10).any():
        raise ValueError("degenerate CSG sides")
    side = np.ptp(np.round(triangles[:, :, 2], 5), axis=1) > 0
    if (abs(cross[side, 2]) > 1e-7 * size[side]).any():
        raise ValueError("CSG walls not parallel to sweep axis")
    for z0, z1 in zip(heights, heights[1:]):
        middle = (z0 + z1) * 0.5
        tri = triangles[
            side
            & (triangles[:, :, 2].min(axis=1) < middle)
            & (triangles[:, :, 2].max(axis=1) > middle)
        ]
        if not len(tri):
            raise ValueError("open interval in CSG surface")
        opposite = np.roll(tri, -1, axis=1)
        crosses = (tri[:, :, 2] < middle) != (opposite[:, :, 2] < middle)
        a, b = tri[crosses], opposite[crosses]
        xy = (
            a[:, :2]
            + (b[:, :2] - a[:, :2])
            * ((middle - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
        )
        endpoints = np.round(xy, 8)
        edges = endpoints.reshape(-1, 2, 2)
        if len(edges) != len(tri) or set(Counter(map(tuple, endpoints)).values()) != {
            2
        }:
            raise ValueError("unclosed section")
        lines = MultiLineString(edges.tolist())
        if not lines.is_simple:
            raise ValueError("ambiguous section")
        region = build_area(lines)
        if (
            not region.is_valid
            or region.is_empty
            or not np.isclose(
                region.boundary.length, lines.length, rtol=1e-7, atol=1e-9
            )
        ):
            raise ValueError("unverified cross section")
        # Remove collinear edge splits introduced by the source triangulation.
        simple = region.simplify(1e-7, preserve_topology=True)
        if simple.symmetric_difference(region).area > 1e-6 * region.area:
            raise ValueError("section simplification changed the outline")
        for poly in convex_polygons(simple):
            xy = np.asarray(poly.exterior.coords)[:-1]
            yield np.vstack(
                [np.column_stack([xy, np.full(len(xy), z)]) for z in (z0, z1)]
            )


def split_extrusions(part, source_pose):
    from .convert import frame, hull

    if (
        not part.is_watertight
        or not part.is_winding_consistent
        or len(part.faces) > 20000
    ):
        raise ValueError("expected a closed CSG solid")
    pose_info, _ = frame(*source_pose)
    rotation = Rotation.from_quat(np.roll(pose_info["quat"], -1)).as_matrix()
    center = part.bounds.mean(axis=0)
    for axis in (2, 1, 0):
        basis = np.roll(rotation, 2 - axis, axis=1)
        triangles = (part.triangles - center) @ basis
        try:
            result = []
            total = 0.0
            for cloud in section_prisms(triangles):
                if len(result) >= MAX_PARTS:
                    raise ValueError("too many CSG prisms")
                stats = {}
                g = hull(cloud @ basis.T + center, stats=stats)
                if stats["hull_volume_m3"] < MIN_VOLUME:
                    raise ValueError("tiny CSG prism")
                total += stats["hull_volume_m3"]
                g.update(approximation="section_prism", local_axis=axis)
                result.append(g)
            if result and np.isclose(total, abs(part.volume), rtol=1e-5, atol=1e-10):
                return result
        except (GEOSException, QhullError, ValueError):
            continue
    raise ValueError("no verified CSG extrusion axis")
