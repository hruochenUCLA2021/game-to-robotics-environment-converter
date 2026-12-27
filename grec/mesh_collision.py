"""Explicitly selected collision proxies for visual-only level meshes."""

import copy
from collections import Counter

import numpy as np

from .areas import ancestors
from .scene import pose


def mesh_choices(snapshot):
    """List selectable nodes and exclusions. Selection always remains explicit."""
    doc = snapshot.doc
    kinds = {n["path"]: n["type"] for n in doc["nodes"]}
    counts = Counter(v["path"] for v in doc["visuals"])
    occupied = set()
    for c in doc["colliders"]:
        occupied.add(c["path"])
        occupied.update(ancestors(c["path"]))
    choices = {}
    for node in doc["visuals"]:
        path = node["path"]
        kind = kinds.get(path)
        reason = None
        if kind != "MeshInstance3D" or counts[path] != 1 or not node["visible"]:
            reason = f"Choose an exact visible MeshInstance3D node path: {path}"
        else:
            for parent in ancestors(path):
                owner = kinds.get(parent, "")
                if owner in ("Area3D", "Skeleton3D") or owner.endswith("Body3D"):
                    reason = f"{path} belongs to {owner} at {parent}"
                    break
            if reason is None and path in occupied:
                reason = f"{path} already contains collision shapes or areas"
        choices[path] = dict(allowed=reason is None, reason=reason)
    return choices


def add_mesh_collisions(snapshot, paths, layer):
    """Return a separate in-memory collision view. Never rewrite the capture."""
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Select each collision mesh exactly once")
    if layer <= 0 or layer > 2**32 - 1 or layer & (layer - 1):
        raise ValueError("Choose a single collision layer for inferred geometry")
    choices = mesh_choices(snapshot)
    by_path = {n["path"]: n for n in snapshot.doc["visuals"]}
    colliders = list(snapshot.doc["colliders"])
    buffers = [snapshot.buf]
    start = len(snapshot.buf)
    decisions = []
    for path in paths:
        if path not in choices:
            raise ValueError(f"Unknown visual collision mesh: {path}")
        if not choices[path]["allowed"]:
            raise ValueError(choices[path]["reason"])
        node = by_path[path]
        basis, origin = pose(node)
        if (
            not np.isfinite(basis).all()
            or not np.isfinite(origin).all()
            or abs(np.linalg.det(basis)) < 1e-12
        ):
            raise ValueError(f"Invalid mesh transform: {path}")
        mesh = snapshot.doc["meshes"][node["mesh"]]
        n = 0
        for surface in mesh["surfaces"]:
            vertices = snapshot.read(surface["v"])
            if "f" in surface:
                faces = snapshot.read(surface["f"], 3, "<i4")
            else:
                faces = np.arange(len(vertices)).reshape(-1, 3)
            if not len(faces):
                continue
            if (
                not np.isfinite(vertices).all()
                or faces.min() < 0
                or faces.max() >= len(vertices)
            ):
                raise ValueError(f"Invalid mesh triangles: {path}")
            # Keep Godot local coordinates and clockwise fronts. The usual
            # collider path applies scale, reflection, and the Y-to-Z transform.
            tri = vertices[faces]
            if np.any(
                np.linalg.norm(
                    np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
                )
                <= 1e-12
            ):
                raise ValueError(f"Degenerate mesh triangles: {path}")
            buffers.append(np.ascontiguousarray(tri, dtype="<f4").tobytes())
            n += len(faces)
        if not n:
            raise ValueError(f"No triangles in selected mesh: {path}")
        size = n * 3 * 3 * 4
        decisions.append(
            dict(
                path=path,
                index=len(colliders),
                source_mesh=mesh.get("resource", ""),
                triangles=n,
                layer=layer,
                provenance="User-selected visual mesh. Synthetic one-sided static collision, no native collider.",
            )
        )
        colliders.append(
            dict(
                path=path,
                kind="ConcavePolygonShape3D",
                original="MeshInstance3D",
                body="StaticBody3D",
                disabled=False,
                layer=layer,
                mask=layer,
                transform=node["transform"],
                points=[start, size],
                backface_collision=False,
            )
        )
        start += size
    enhanced = copy.copy(snapshot)
    enhanced.buf = b"".join(buffers)
    enhanced.doc = dict(snapshot.doc, colliders=colliders)
    return enhanced, decisions
