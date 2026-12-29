"""Optional, conservative backing for one-sided, nearly level surface panels."""

from collections import Counter

import numpy as np
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation
from shapely import MultiPoint, STRtree, box, get_parts, union_all
from shapely.errors import GEOSException

from .convert import bounds, hull
from .layered import convex_polygons
from .surfaces import HALF_THICKNESS

# Local refinement is optional. Bound the extra seams on any one deck and in
# the scene as a whole. Small spaces are better left with the original shell.
MAX_PARTS_PER_PANEL = 32
MAX_EXTRA_PARTS = 512
LOCAL_DEPTH = 0.020
# Internal vertical sides can clamp a penetrating sphere between two
# opposing normals. Extend only the *bottom* of each piece laterally, so
# its internal side contacts provide upward support. Leave the upper plane
# and the outer boundary in place.
RUN_PER_DROP = 3.0
GUARD = RUN_PER_DROP * LOCAL_DEPTH + 0.010


def footprint(g):
    """Bound XY and the lowest possible upper surface of a convex proxy."""
    if g["kind"] == "plane":
        from shapely.geometry import Polygon

        from .boundary import normal

        if abs(normal(g)[2]) < 1.0e-6:
            return Polygon(), np.inf, np.inf
        raise ValueError("unbounded inclined surface")
    if g["kind"] == "mesh":
        matrix = Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
        verts = np.asarray(g["vertices"]) @ matrix.T + g["pos"]
        # These are the converter's outward-wound convex MJCF hulls. A tower
        # rooted below the floor has no walkable space inside its volume.
        tri = verts[np.asarray(g["faces"])]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        upper = tri[normal[:, 2] > 0]
        low = np.min(upper[:, :, 2]) if len(upper) else np.min(verts[:, 2])
        return MultiPoint(verts[:, :2]).convex_hull, low, np.max(verts[:, 2])
    lo, hi = bounds(g)
    low = lo[2]
    # Exact upright primitives have a flat top. The full vertical extent
    # conservatively covers tilted bodies, height fields and rounded shapes.
    if g["kind"] in ("box", "cylinder") and not np.any(np.asarray(g["quat"])[1:3]):
        low = hi[2]
    return box(*lo[:2], *hi[:2]), low, hi[2]


def local_parts(original, section, risks, budget):
    """Partition the original top, retaining its 4 mm prism over lower surfaces.

    Never delete the existing solid. Every piece is extruded along the same
    normal as the original. Only a piece whose whole hull misses the protected
    region can also extend vertically down to 20 mm.
    """
    points, normal = section
    face = MultiPoint(points[:, :2]).convex_hull
    if face.area < 1.8 or budget < 2:
        return
    # An edge seam often overlaps a neighbouring slope along the rim. Keep
    # a thin perimeter in that case. Bound each connected obstruction from
    # above, so cut complexity does not grow with its triangle count.
    blocked = union_all([g.intersection(face) for g in risks])
    safe = face
    if blocked.distance(face.boundary) < GUARD:
        safe = face.buffer(-GUARD, join_style="mitre")
    pieces = get_parts(blocked.intersection(safe))
    if len(pieces) > MAX_PARTS_PER_PANEL:
        return
    zones = [
        box(*g.bounds).buffer(GUARD, join_style="mitre")
        for g in pieces
        if not g.is_empty
    ]
    if zones:
        safe = safe.difference(union_all(zones))
    if safe.area < 1.8 or safe.buffer(-0.30).is_empty:
        return
    backed = convex_polygons(safe)
    thin = convex_polygons(face.difference(safe))
    if len(backed) + len(thin) > budget:
        return
    # Lift every point back onto the very same plane. The check also rejects
    # malformed source data rather than projecting it onto an invented level.
    origin = points[0]
    if np.max(abs((points - origin) @ normal)) > 1e-8:
        return

    def lift(polygon):
        if polygon.geom_type != "Polygon" or polygon.is_empty or not polygon.is_valid:
            raise ValueError("Invalid support footprint")
        xy = np.asarray(polygon.exterior.coords)[:-1]
        z = origin[2] - (xy - origin[:2]) @ normal[:2] / normal[2]
        return np.column_stack([xy, z])

    output = []
    for deep, polys in [(True, backed), (False, thin)]:
        for poly in sorted(polys, key=lambda g: (-g.area, g.bounds)):
            top = lift(poly)
            drop = LOCAL_DEPTH if deep else 2 * HALF_THICKNESS
            bottom = poly.buffer(RUN_PER_DROP * drop, quad_segs=2).intersection(face)
            # Thin bevels overlap only inside the old prism, so the original
            # underside above a protected passage stays exactly in place.
            delta = [0.0, 0.0, drop] if deep else drop * normal
            cloud = [top, top - 2 * HALF_THICKNESS * normal, lift(bottom) - delta]
            stats = {}
            part = dict(original, **hull(np.vstack(cloud), stats=stats))
            if stats["hull_volume_m3"] < 1.0e-8:
                return
            part.update(
                id=f"{original['id']}_s{len(output):02d}", split_from=original["id"]
            )
            if deep:
                # Include oblique bottom edges when verifying the actual
                # replacement. A bound which merely touches can also veto it.
                footprint_xy = footprint(part)[0]
                if any(footprint_xy.distance(g) < 0.001 for g in risks):
                    return
                part.update(approximation="backed_surface", depth_mm=20.0)
            output.append(part)
    # Also test the union independently of the two convex covers.
    if abs(sum(poly.area for poly in backed + thin) - face.area) > 1.0e-9 * face.area:
        return
    return output, safe.area, face.area


def choose_backing(groups, *, incomplete):
    """Resolve every option against the unmodified model before applying changes.

    The top of an overlapping solid might be the floor of a lower passage.
    Retain the original panel in that case. A disjoint footprint inside a mesh
    bounding box can still qualify. Every decision refers to a stable geom ID.
    """
    options = {i: g.pop("_backing") for i, g in enumerate(groups) if "_backing" in g}
    sections = {i: g.pop("_section") for i, g in enumerate(groups) if "_section" in g}
    rows = []
    info = dict(
        scope="Uncropped, selected collision layer only. Conservative overlap of exported solids. Check omitted gameplay and moving objects separately.",
        depth_mm=20,
        considered=len(options),
        decisions=rows,
    )
    if options and not incomplete:
        try:
            footprints, low, _ = map(np.asarray, zip(*(footprint(g) for g in groups)))
            index = STRtree(footprints)
        except (ValueError, GEOSException):
            incomplete = "bounds_unavailable"
    selected = {}
    divided = {}
    remaining = MAX_EXTRA_PARTS
    for i, candidate in options.items():
        row = dict(id=groups[i]["id"], path=groups[i]["path"])
        rows.append(row)
        if incomplete:
            row["decision"] = incomplete
            continue
        try:
            shape, _, top = footprint(candidate)
            candidates = index.query(shape)
            # The existing front-aligned panel already extends 4 mm. Protect
            # every footprint with possible support below that underside.
            lower = candidates[(candidates != i) & (low[candidates] < top - 0.004)]
            blockers = [
                int(j)
                for j in sorted(lower)
                if shape.intersection(footprints[j]).area > 0.0
            ]
        except (ValueError, GEOSException):
            row["decision"] = "bounds_unavailable"
            continue
        if blockers:
            row.update(
                decision="possible_lower_surface",
                overlaps=len(blockers),
                examples=[groups[j]["id"] for j in blockers[:4]],
            )
            if i in sections and remaining and len(blockers) <= 256:
                try:
                    split = local_parts(
                        groups[i],
                        sections[i],
                        footprints[blockers],
                        min(remaining + 1, MAX_PARTS_PER_PANEL),
                    )
                except (ValueError, QhullError, GEOSException):
                    split = None
                if split:
                    parts, area, total = split
                    divided[i] = parts
                    remaining -= len(parts) - 1
                    row.update(
                        decision="partly_backed",
                        parts=[g["id"] for g in parts],
                        backed_area_m2=area,
                        projected_area_m2=total,
                    )
        else:
            selected[i] = candidate
            row["decision"] = "backed"
    for i, candidate in selected.items():
        groups[i].update(candidate)
    if divided:
        groups[:] = [g for i, old in enumerate(groups) for g in divided.get(i, [old])]
        info["extra_parts"] = MAX_EXTRA_PARTS - remaining
        info["partition"] = dict(
            depth_mm=LOCAL_DEPTH * 1000,
            guard_mm=GUARD * 1000,
            lower_edge_run_per_drop=RUN_PER_DROP,
            max_parts_per_panel=MAX_PARTS_PER_PANEL,
            max_extra_parts=MAX_EXTRA_PARTS,
            partly_backed=len(divided),
        )
    info.update(
        applied=len(selected), counts=dict(Counter(r["decision"] for r in rows))
    )
    return info


def guard_box_seams(groups, decisions):
    """Place internal shoulders inside two compatible, adjacent solid boxes.

    Only single-box proxies for separate concave-mesh sources are eligible.
    Original box nodes, multi-part proxies, partial selections and frozen
    bodies retain their exact source representation. Keep every source ID.
    """
    from collections import defaultdict

    by_id = {g["id"]: g for g in groups}
    rectangles = {}
    edges = defaultdict(list)
    shifts = {}
    reach = RUN_PER_DROP * LOCAL_DEPTH
    for row in decisions:
        if (
            row["status"] != "exported"
            or row["kind"] != "ConcavePolygonShape3D"
            or row.get("partial_selection")
            or row.get("frozen")
            or len(row["ids"]) != 1
        ):
            continue
        key = row["ids"][0]
        g = by_id[key]
        if g["kind"] != "box" or g.get("frozen_from"):
            continue
        rot = Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
        aligned = np.rint(rot)
        dims = np.asarray(g["size"])
        # Discard tiny rotation noise only when *every* corner moves by
        # at most one micrometre per axis, including coordinate rounding.
        shift = float((abs(rot - aligned) @ dims).max() / 2) + 5e-10
        if shift > 1.0e-6 or not np.array_equal(aligned.T @ aligned, np.eye(3)):
            continue
        half = (abs(aligned) @ dims) * 0.5
        if half[2] < LOCAL_DEPTH or min(half[:2]) < 0.30 or max(half[:2]) >= 128.0:
            continue
        b = np.round(np.array([g["pos"] - half, g["pos"] + half]), 9)
        rectangles[key] = b
        shifts[key] = shift
        for axis in (0, 1):
            for side in (0, 1):
                edge = (
                    axis,
                    b[side, axis],
                    *b[:, 1 - axis],
                    *b[:, 2],
                    g["layer"],
                    g["friction"],
                    g["material_source"],
                )
                edges[edge].append((side, key))

    neighbours = defaultdict(list)
    for edge, ends in edges.items():
        if len(ends) == 2 and ends[0][0] != ends[1][0]:
            for (side, key), (_, other) in (ends, ends[::-1]):
                neighbours[key].append((edge[0], side, other))

    prepared = {}
    rows = []
    for key, shared in neighbours.items():
        b = rectangles[key]
        xy = box(*b[0, :2], *b[1, :2])
        # MJCF mesh vertices are float32 in the compiled model. A single
        # outward unit at each horizontal half-extent guards edge-inclusive
        # rays against rounding after recentering. Never widen the Z extent.
        pad = np.spacing(((b[1, :2] - b[0, :2]) * 0.5).astype(np.float32)).astype(float)
        if pad.max() > 1e-5:
            return {"status": "skipped", "reason": "box precision limit", "parts": []}
        expanded = b.copy()
        expanded[0, :2] -= pad
        expanded[1, :2] += pad
        cloud = [
            [x, y, z] for x in expanded[:, 0] for y in expanded[:, 1] for z in b[:, 2]
        ]
        neighbours_xy = [xy]
        for axis, side, other in shared:
            adj = rectangles[other]
            neighbours_xy.append(box(*adj[0, :2], *adj[1, :2]))
            for end in (0, 1):
                # Inset both ends. At a re-entrant corner the convex hull of
                # perpendicular shoulders cannot cut across an empty quadrant.
                v = b[1].copy()
                v[axis] = b[side, axis] + (2 * side - 1) * reach
                v[1 - axis] = b[end, 1 - axis] + (1 - 2 * end) * GUARD
                v[2] -= LOCAL_DEPTH
                cloud.append(v)
        try:
            mesh = hull(np.asarray(cloud))
            projection = footprint(mesh)[0]
            allowed = union_all(neighbours_xy).buffer(
                float(pad.max()), join_style="mitre"
            )
            if not allowed.covers(projection) or not projection.covers(xy):
                return {
                    "status": "skipped",
                    "reason": "unverified box cover",
                    "parts": [],
                }
        except (ValueError, GEOSException, QhullError):
            return {"status": "skipped", "reason": "invalid box cover", "parts": []}
        prepared[key] = mesh
        rows.append(
            dict(
                id=key,
                adjacent=[v[2] for v in shared],
                original_bounds=b,
                max_axis_shift_m=shifts[key] + float(pad.max()),
                edge_rounding_xy_m=pad,
            )
        )
    for key, mesh in prepared.items():
        g = by_id[key]
        del g["size"]
        g.update(mesh, approximation="internal_box_shoulders")
    return dict(
        status="applied" if rows else "no_matches",
        parts=rows,
        depth_mm=1000 * LOCAL_DEPTH,
        run_mm=1000 * reach,
    )
