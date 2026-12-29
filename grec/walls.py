"""Identify optional game boundaries without treating every collision-only object as a wall."""

from collections import Counter
from copy import copy

import numpy as np

from .areas import ancestors
from .boundary import normal, plane
from .scene import pose

VERTICAL_TOL = 1e-5  # tolerate Godot's float32 roundoff after rotations
TAG = "grec_invisible_wall"


def add_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--invisible-walls",
        choices=("keep", "ignore"),
        help="Keep game boundaries or ignore upright world limits without associated art "
        "and tagged walls. Default: ignore for --preset go2, keep otherwise.",
    )
    group.add_argument(
        "--ignore-wall",
        action="append",
        default=[],
        metavar="SHAPE_PATH",
        help="Ignore only this exact static vertical boundary or upright thin box. "
        "Repeat for more. All other walls stay enabled, including with --preset go2.",
    )


def upright_box(c):
    """Require a thin horizontal axis and a vertical axis in world coordinates."""
    a, t = pose(c)
    scale = np.linalg.norm(a, axis=0)
    lengths = np.asarray(c["size"]) * scale
    if not np.isfinite(np.r_[t, lengths]).all() or min(lengths) <= 0:
        return False
    axes = a / scale
    if not np.allclose(axes.T @ axes, np.eye(3), atol=VERTICAL_TOL, rtol=0):
        return False
    thin = np.argmin(lengths)
    return bool(
        abs(axes[2, thin]) <= VERTICAL_TOL
        and np.min(np.linalg.norm(axes[:2], axis=0)) <= VERTICAL_TOL
        and 2 * lengths[thin] <= np.partition(lengths, 1)[1]
    )


def select(snapshot, layer, mode=None, paths=()):
    """Return a collision view with stable source indices and an explicit decision log.

    Disabling only the chosen shapes in a copy also keeps recovery algorithms
    from using ignored walls as obstacles. Never change the source snapshot.
    """
    if mode not in (None, "keep", "ignore") or (paths and mode is not None):
        raise ValueError("Choose a wall mode or individual wall paths")
    selected = set(paths)
    if len(selected) != len(paths):
        raise ValueError("Specify each wall shape path only once")
    mode = "selected" if selected else mode or "keep"
    doc = snapshot.doc
    colliders = doc["colliders"]
    nodes = {n["path"]: n for n in doc.get("nodes", [])}
    candidates = []
    for i, c in enumerate(colliders):
        path = c["path"]
        tagged = TAG in nodes.get(path, {}).get("groups", [])
        if path in selected or tagged or c["kind"] == "WorldBoundaryShape3D":
            candidates.append((i, c, tagged))
    info = dict(mode=mode, ignored=[], decisions=[])
    if not candidates and not selected:
        return snapshot, info

    counts = Counter(c["path"] for c in colliders)
    # A collider can be below a MeshInstance or share a body with its artwork.
    art = {v["path"] for v in doc["visuals"] if v.get("visible", True)}
    owners = {a for path in art for a in ancestors(path)}
    changed = list(colliders)
    for index, c, tagged in candidates:
        path, kind = c["path"], c["kind"]
        body = path.rpartition("/")[0] or "."
        explicit = path in selected
        reason = None
        if (
            c["disabled"]
            or c["body"] != "StaticBody3D"
            or not (int(c["layer"]) & layer)
        ):
            reason = "not_active_static_layer"
        elif (
            counts[path] != 1
            or c.get("original")
            or nodes.get(path, {}).get("type") != "CollisionShape3D"
        ):
            reason = "not_unique_collision_shape"
        elif kind == "WorldBoundaryShape3D":
            try:
                if abs(normal(plane(c))[2]) > VERTICAL_TOL:
                    reason = "nonvertical_plane"
            except (ValueError, np.linalg.LinAlgError):
                reason = "invalid_plane"  # Preserve the normal conversion diagnostic.
        elif kind != "BoxShape3D" or not upright_box(c):
            reason = "not_upright_thin_box"
        if (
            not reason
            and not explicit
            and not tagged
            and (body in owners or any(p in art for p in ancestors(path)))
        ):
            reason = "associated_visual"
        if reason and explicit:
            raise ValueError(f"Cannot ignore wall {path}: {reason}")
        remove = not reason and (mode == "ignore" or explicit)
        if remove:
            changed[index] = dict(c, disabled=True)
            info["ignored"].append(
                {
                    k: c[k]
                    for k in (
                        "path",
                        "kind",
                        "layer",
                        "transform",
                        "size",
                        "normal",
                        "distance",
                    )
                    if k in c
                }
            )
        info["decisions"].append(
            dict(
                path=path,
                kind=kind,
                index=index,
                ignored=remove,
                reason=reason
                or (
                    "explicit_path"
                    if explicit
                    else "tagged_wall"
                    if tagged
                    else "vertical_world_boundary"
                ),
            )
        )
    unknown = selected.difference(row["path"] for row in info["ignored"])
    if unknown:
        raise ValueError("Unknown wall shape path: " + ", ".join(sorted(unknown)))
    if not info["ignored"]:
        return snapshot, info
    view = copy(snapshot)
    view.doc = dict(doc, colliders=changed)
    return view, info


def solid_interiors(snap, shapes, centers):
    """Find paths inside closed, visible Godot CSG solids after opening a boundary.

    A one-sided triangle shell may leave an entire sealed volume free. Test
    the original solid, not a convex hull, so actual tunnels stay open.
    """
    import trimesh

    active = {
        s["path"]
        for s in shapes
        if s.get("source") == "ConcavePolygonShape3D"
        and s.get("approximation") != "hollow_csg"
    }
    active.intersection_update(v["path"] for v in snap.doc["visuals"] if v["visible"])
    hits = {}
    for c in snap.doc["colliders"]:
        if (
            c.get("original") != "CSGShape3D"
            or c["path"] not in active
            or "points" not in c
        ):
            continue
        a, t = pose(c)
        v = snap.read(c["points"]) @ a.T + t
        if not len(v):
            continue
        inside_bounds = ((centers > v.min(0)) & (centers < v.max(0))).all(axis=1)
        if not inside_bounds.any():
            continue
        faces = np.arange(len(v)).reshape(-1, 3)
        if np.linalg.det(a) > 0:
            faces = faces[:, ::-1]
        mesh = trimesh.Trimesh(vertices=v, faces=faces, process=True)
        if mesh.is_volume:
            count = int(mesh.contains(centers[inside_bounds]).sum())
            if count:
                hits[c["path"]] = count
    return hits
