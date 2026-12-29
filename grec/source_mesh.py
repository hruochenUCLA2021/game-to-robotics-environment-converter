"""Optional source triangle collision for static USD shapes, keyed by capture index.

MuJoCo retains its regular proxies. Only substitute a *whole* collider, never a
partial ROI selection, a trigger, unselected artwork or a failed decomposition.
"""

import numpy as np
import trimesh

from .scene import pose

# Keep flat decks continuous. Bound the residual, non-planar pieces to
# limit contributions from distant surfaces to a single PhysX shape.
MAX_SPATIAL_FACES = 128
# In the Isaac Sim 5.1 CPU contact sweep, unsplit horizontal box meshes
# produced invalid material-face indices at 4 m and above. Keep the largest
# tested clean height as a heuristic for the optional auto mode.
MAX_COMPACT_Z_M = 2.0


def raw_mesh(snap, collider, index, parts, *, clean=False):
    a, t = pose(collider)
    front = np.linalg.det(a)
    if not np.isfinite(front) or front == 0:
        raise ValueError("singular source transform")
    # Keep the translation in double precision in the USD xform.
    points = snap.read(collider["points"]) @ a.T
    if not len(points) or len(points) % 3 or not np.isfinite(points).all():
        raise ValueError("incomplete source triangles")
    vertices, indices = np.unique(
        points.astype(np.float32), axis=0, return_inverse=True
    )
    faces = indices.reshape(-1, 3)
    if front > 0:  # Godot uses clockwise fronts, USD uses right-handed winding.
        faces = faces[:, ::-1]
    tri = vertices[faces].astype(float)
    areas = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    invalid = np.count_nonzero(areas <= 1e-12)
    if clean and invalid and np.isfinite(areas).all():
        faces = faces[areas > 1.0e-12]
        if not len(faces):
            raise ValueError("no nondegenerate source triangle")
        used, remap = np.unique(faces, return_inverse=True)
        vertices = vertices[used]
        faces = remap.reshape(-1, 3)
        tri = vertices[faces].astype(float)
        areas = areas[areas > 1.0e-12]
    if not np.isfinite(areas).all() or np.any(areas <= 1e-12):
        raise ValueError("degenerate source triangles at USD precision")
    both = collider["backface_collision"]
    # USD doubleSided is a rendering hint. Author both windings for PhysX.
    if both:
        faces = np.vstack([faces, faces[:, ::-1]])
    return dict(
        id=f"source_{index:05}",
        kind="mesh",
        source=collider["kind"],
        path=collider["path"],
        source_index=index,
        replaces=[g["id"] for g in parts],
        layer=collider["layer"],
        friction=collider.get("friction", 0.8),
        material_source=parts[0]["material_source"],
        pos=t,
        quat=[1.0, 0.0, 0.0, 0.0],
        vertices=vertices,
        faces=faces,
        source_triangles=len(tri),
        backface_collision=both,
        spatial_face_limit=MAX_SPATIAL_FACES,
    )


def spatial_parts(centers, ids, limit):
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Invalid source mesh partition limit")
    if len(ids) <= limit:
        return [ids]
    points = centers[ids]
    axis = int(np.argmax(np.ptp(points, axis=0)))
    order = ids[np.argsort(points[:, axis], kind="stable")]
    half = len(order) // 2
    return spatial_parts(centers, order[:half], limit) + spatial_parts(
        centers, order[half:], limit
    )


def level_parts(g):
    """Separate flat decks from the rest of a non-planar triangle collider.

    A large shape spanning several elevations can trigger missing face-index
    warnings when reading PhysX contact reports. Bins affect grouping only.
    Never move, smooth or drop a vertex. Keep reverse faces in the same prim.
    """
    if g.get("single_closed_convex"):
        return [g]
    faces = np.asarray(g["faces"])
    vertices = np.asarray(g["vertices"], dtype=float)
    n = g["source_triangles"]
    heights = vertices[faces[:n], 2]
    level = np.ptp(heights, axis=1) < 0.001
    buckets = np.round(heights.mean(axis=1), 2)
    # Leave isolated near-level triangles in the common mesh.
    if not level.any() and n <= g.get("spatial_face_limit", n):
        return [g]
    candidates = np.flatnonzero(level)
    ordered = candidates[np.argsort(buckets[candidates], kind="stable")]
    groups = (
        np.split(ordered, np.flatnonzero(np.diff(buckets[ordered])) + 1)
        if len(ordered)
        else []
    )
    sets = []
    for ids in groups:
        if len(ids) > 1:
            sets.append(ids)
        else:
            level[ids] = False
    if not level.all():
        centers = vertices[faces[:n]].mean(axis=1)
        sets = (
            spatial_parts(
                centers, np.flatnonzero(~level), g.get("spatial_face_limit", n)
            )
            + sets
        )
    if len(sets) < 2:
        return [g]
    result = []
    for i, ids in enumerate(sets):
        if g["backface_collision"]:
            ids = np.r_[ids, ids + n]
        used, remap = np.unique(faces[ids], return_inverse=True)
        result.append(
            dict(
                g,
                id=f"{g['id']}_p{i:04}",
                vertices=vertices[used],
                faces=remap.reshape(-1, 3),
            )
        )
    return result


def select_source_meshes(snap, shapes, report):
    from .convert import FREEZE_OPTIONS

    frozen = FREEZE_OPTIONS.get(report.get("freeze_bodies"), ())
    if snap is None or "collision_decisions" not in report:
        raise ValueError(
            "USD source meshes require a static conversion and its snapshot"
        )
    lookup = {g["id"]: g for g in shapes}
    result = []
    skipped = []
    boxes = []
    for row in report["collision_decisions"]:
        if row["status"] != "exported" or row["kind"] != "ConcavePolygonShape3D":
            continue
        index = row["index"]
        c = snap.doc["colliders"][index]
        if (
            c["path"] != row["path"]
            or c["kind"] != row["kind"]
            or c["body"] not in ("StaticBody3D", *frozen)
            or c["disabled"]
            or not (int(c["layer"]) & report["layer"])
        ):
            raise ValueError("Source collider does not match the export decisions")
        try:
            if row.get("partial_selection"):
                raise ValueError("partial ROI selection")
            if type(c.get("backface_collision")) is not bool:
                raise ValueError("missing backface_collision, recapture the source")
            parts = [lookup[key] for key in row["ids"]]
            if (
                report.get("usd_mesh") == "auto"
                and len(parts) > 1
                and all(
                    g["kind"] == "box" and g.get("approximation") != "hollow_csg"
                    for g in parts
                )
            ):
                # Preserve a verified multi-box cover of a complex solid.
                # A single primitive can retain its original triangle faces
                # and the original ray behavior for starts inside the object.
                boxes.append(dict(index=index, path=c["path"], ids=list(row["ids"])))
                continue
            mesh = raw_mesh(snap, c, index, parts, clean="recoveries" in report)
            removed = len(snap.read(c["points"])) // 3 - mesh["source_triangles"]
            if removed:
                report.setdefault("removed_degenerate_faces", []).append(
                    dict(path=c["path"], count=removed)
                )
            if c.get("original") == "MeshInstance3D":
                mesh["inferred_from"] = c["path"]
            # A small closed convex collider already has a tight extent.
            # Splitting a six-sided box into caps and walls adds unnecessary
            # broad-phase entries and exposes extra internal boundaries.
            compact_height = (
                report.get("usd_mesh") != "auto"
                or np.ptp(mesh["vertices"][:, 2]) <= MAX_COMPACT_Z_M
            )
            if (
                compact_height
                and mesh["source_triangles"] <= MAX_SPATIAL_FACES
                and len(parts) == 1
            ):
                surface = trimesh.Trimesh(
                    mesh["vertices"],
                    mesh["faces"][: mesh["source_triangles"]],
                    process=False,
                )
                if surface.is_watertight and surface.is_convex:
                    mesh["single_closed_convex"] = True
            if c["body"] in frozen:
                mesh["frozen_from"] = c["body"]
            mesh["usd_ids"] = [p["id"] for p in level_parts(mesh)]
            result.append(mesh)
        except ValueError as exc:
            skipped.append(dict(index=index, path=c["path"], reason=str(exc)))
    report["usd_source"] = dict(
        meshes=len(result),
        usd_mesh_prims=sum(len(g["usd_ids"]) for g in result),
        spatial_face_limit=MAX_SPATIAL_FACES,
        single_closed_convex=sum(bool(g.get("single_closed_convex")) for g in result),
        source_triangles=sum(g["source_triangles"] for g in result),
        authored_triangles=sum(len(g["faces"]) for g in result),
        two_sided=sum(g["backface_collision"] for g in result),
        replaced_mjcf_parts=sum(len(g["replaces"]) for g in result),
        retained_proxies=skipped,
    )
    if report.get("usd_mesh") == "auto":
        report["usd_source"]["box_sources"] = boxes
        report["usd_source"]["compact_z_limit_m"] = MAX_COMPACT_Z_M
    return result


def compose_usd(shapes, meshes, report):
    """Expand the sidecar only after checking the many-to-one correspondence."""
    by_id = {g["id"]: g for g in shapes}
    rows = {r["index"]: r for r in report.get("collision_decisions", [])}
    native = {}
    replaced = set()
    for g in meshes:
        row = rows[g["source_index"]]
        ids = g["replaces"]
        n = g["source_triangles"]
        both = g["backface_collision"]
        faces = np.asarray(g["faces"])
        if (
            g["id"] != f"source_{g['source_index']:05}"
            or g["id"] in by_id
            or g["kind"] != "mesh"
            or g["source"] != "ConcavePolygonShape3D"
            or row["kind"] != g["source"]
            or row["status"] != "exported"
            or row.get("partial_selection")
            or row["path"] != g["path"]
            or not ids
            or ids != row["ids"]
            or len(set(ids)) != len(ids)
            or replaced.intersection(ids)
            or type(both) is not bool
            or n <= 0
            or faces.shape != (n * (2 if both else 1), 3)
            or (both and not np.array_equal(faces[n:], faces[:n, ::-1]))
        ):
            raise ValueError("invalid USD source mesh correspondence or winding")
        for key in ids:
            if g.get("frozen_from") != by_id[key].get("frozen_from"):
                raise ValueError("USD frozen body mismatch")
            if any(
                g[k] != by_id[key][k] for k in ("source", "layer", "path", "friction")
            ):
                raise ValueError("USD source mesh provenance mismatch")
        blocks = level_parts(g) if "usd_ids" in g else [g]
        if [p["id"] for p in blocks] != g.get("usd_ids", [g["id"]]):
            raise ValueError("USD source patch id mismatch")
        native[ids[0]] = blocks
        replaced.update(ids)
    info = report["usd_source"]
    box_rows = info.get("box_sources", [])
    if (report.get("usd_mesh") == "auto") != ("box_sources" in info):
        raise ValueError("unexpected USD box mapping")
    if "box_sources" in info:
        expected = sorted(
            key
            for key, row in rows.items()
            if row["status"] == "exported" and row["kind"] == "ConcavePolygonShape3D"
        )
        accounted = [g["source_index"] for g in meshes]
        accounted.extend(item["index"] for item in box_rows)
        accounted.extend(item["index"] for item in info["retained_proxies"])
        if sorted(accounted) != expected:
            raise ValueError("incomplete USD representation decisions")
    box_ids = set()
    for item in box_rows:
        row = rows[item["index"]]
        ids = item["ids"]
        if (
            not ids
            or row["status"] != "exported"
            or row.get("partial_selection")
            or row["path"] != item["path"]
            or row["kind"] != "ConcavePolygonShape3D"
            or row["ids"] != ids
            or replaced.intersection(ids)
            or box_ids.intersection(ids)
            or len(set(ids)) != len(ids)
            or any(
                by_id[key]["kind"] != "box" or by_id[key]["path"] != item["path"]
                for key in ids
            )
        ):
            raise ValueError("invalid USD box mapping")
        box_ids.update(ids)
    if len(native) != info["meshes"] or len(replaced) != info["replaced_mjcf_parts"]:
        raise ValueError("USD source mapping count mismatch")
    if (
        sum(map(len, native.values())) != info.get("usd_mesh_prims", len(native))
        or sum(bool(g.get("single_closed_convex")) for g in meshes)
        != info.get("single_closed_convex", 0)
        or sum(g["source_triangles"] for g in meshes) != info["source_triangles"]
        or sum(len(g["faces"]) for g in meshes) != info["authored_triangles"]
        or sum(g["backface_collision"] for g in meshes) != info["two_sided"]
    ):
        raise ValueError("USD source mesh summary mismatch")
    return [
        p
        for g in shapes
        if g["id"] not in replaced or g["id"] in native
        for p in native.get(g["id"], [g])
    ]


def surface_hits(meshes, segments):
    """Closest front and back intersections with the authored USD source triangles.

    Keep both windings at coincident distances. Single-hit intersectors can
    otherwise miss a front behind a nearer, non-colliding back face.
    """
    from scipy.spatial.transform import Rotation
    from trimesh.ray.ray_triangle import RayMeshIntersector

    segments = np.asarray(segments, dtype=float)
    origin = segments[:, 0]
    delta = segments[:, 1] - origin
    length = np.linalg.norm(delta, axis=1)
    if not np.isfinite(segments).all() or np.any(length <= 0.0):
        raise ValueError("Expected finite segments with positive lengths")
    direction = delta / length[:, None]
    distances = np.full((2, len(origin)), np.inf)
    if not meshes:
        return distances
    triangles = []
    for g in meshes:
        rot = Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
        points = np.asarray(g["vertices"]) @ rot.T + g["pos"]
        triangles.append(points[np.asarray(g["faces"])])
    tri = np.vstack(triangles)
    mesh = trimesh.Trimesh(
        tri.reshape(-1, 3), np.arange(tri.size // 3).reshape(-1, 3), process=False
    )
    query = RayMeshIntersector(mesh)
    for start in range(0, len(origin), 4096):
        sl = slice(start, start + 4096)
        face, row = query.intersects_id(origin[sl], direction[sl], multiple_hits=True)
        if not len(row):
            continue
        row = row + start
        normal = mesh.face_normals[face]
        dot = (direction[row] * normal).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = ((tri[face, 0] - origin[row]) * normal).sum(axis=1) / dot
        valid = (d >= 0) & (d <= length[row] + 1e-7)
        np.minimum.at(distances, ((dot[valid] > 0).astype(int), row[valid]), d[valid])
    return distances


def route_support(meshes, model, data, pts, stride):
    """Offline geometric screen. Shared primitives use MJ rays, source faces use
    the exact authored triangles. This does not predict PhysX cooking or contacts.
    """
    import mujoco as mj

    from .godot_query import route_segments

    segments = route_segments(pts, stride)
    front, _ = surface_hits(meshes, segments)
    n = len(pts)
    group = model.geom_group.copy()
    try:
        for g in meshes:
            for name in g["replaces"]:
                model.geom(name).group[0] = 1
        mask = np.array([1, 0, 1, 1, 1, 1], np.uint8)
        geomid = np.empty(1, np.int32)
        down = np.array([0.0, 0.0, -1.0])
        shared = np.array(
            [mj.mj_ray(model, data, p, down, mask, 1, -1, geomid) for p in pts]
        )
    finally:
        model.geom_group[:] = group
    shared[(shared < 0) | (shared > 1.35)] = np.inf
    floor = np.minimum(front[:n], shared)
    floor[~np.isfinite(floor)] = -1.0
    overhead = np.isfinite(front[n : 2 * n])
    horizontal = np.isfinite(front[2 * n :])
    return (
        floor,
        overhead,
        dict(
            scope="Source triangle front intersections plus shared MJCF support. Geometric screen only.",
            upward_hits=int(overhead.sum()),
            horizontal_hits=int(horizontal.sum()),
        ),
    )
