"""Opt in to a narrowly defined Jolt primitive-scale correction.

For an unrotated, unscaled shape relative to a single static body, Jolt
validates the enclosing body scale after applying the local shape offset.
Its adjustment therefore changes the offset as well as the dimensions.
"""

import copy
import re
from collections import Counter

import numpy as np


def match_scales(snapshot):
    if (
        snapshot.doc.get("physics_engine") != "Jolt Physics"
        or snapshot.doc.get("frames") != 0
    ):
        raise ValueError(
            "Jolt matching requires a static snapshot explicitly configured for Jolt Physics"
        )
    colliders = snapshot.doc["colliders"]
    counts = Counter(
        c["path"].rpartition("/")[0] or "." for c in colliders if not c["disabled"]
    )
    nodes = {n["path"]: n for n in snapshot.doc["nodes"]}
    updated = list(colliders)
    records = []
    for index, c in enumerate(colliders):
        parent = c["path"].rpartition("/")[0] or "."
        body = nodes.get(parent, {})
        if (
            c["kind"] not in ("SphereShape3D", "CylinderShape3D", "CapsuleShape3D")
            or c["body"] != "StaticBody3D"
            or body.get("type") != "StaticBody3D"
            or c["disabled"]
            or counts[parent] != 1
            or "transform" not in body
        ):
            continue
        b = np.asarray(body["transform"], dtype=float)
        raw = np.asarray(c["transform"], dtype=float)
        if not np.isfinite([b, raw]).all() or not np.allclose(
            b[:3], raw[:3], rtol=0, atol=1e-7
        ):
            continue
        scale = np.linalg.norm(b[:3], axis=1)
        if min(scale) < 1e-6 or np.linalg.det(b[:3]) <= 0:
            continue
        rotation = b[:3] / scale[:, None]
        if not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-6):
            continue
        fixed = scale.copy()
        axes = [0, 2] if c["kind"] == "CylinderShape3D" else [0, 1, 2]
        if np.ptp(scale[axes]) <= 1e-5:
            continue
        fixed[axes] = np.mean(scale[axes])
        offset = np.linalg.solve(b[:3].T, raw[3] - b[3])
        target = raw.copy()
        target[:3] = rotation * fixed[:, None]
        target[3] = b[3] + target[:3].T @ offset
        updated[index] = dict(c, transform=target.tolist())
        records.append(
            dict(
                index=index,
                path=c["path"],
                body_name=parent.split("/")[-1],
                kind=c["kind"],
                original_scale=scale.tolist(),
                effective_scale=fixed.tolist(),
                original_origin=raw[3].tolist(),
                effective_origin=target[3].tolist(),
            )
        )
    view = copy.copy(snapshot)
    view.doc = dict(snapshot.doc, colliders=updated)
    return view, records


_SCALE_ERROR = re.compile(
    r"ERROR: Failed to correctly scale body '(.+):<StaticBody3D#\d+>'\. A scale of "
    r"\(([^()]+)\) is not supported by Jolt Physics for this shape/body\. "
    r"The scale will instead be treated as \(([^()]+)\)\."
)


def validate_scale_messages(errors, records):
    """Allow only the exact expected multiset, retaining every source diagnostic."""
    remaining = list(records)
    if len(remaining) != len(errors):
        raise ValueError("Godot error count differs from the expected Jolt adjustments")
    for error in errors:
        match = _SCALE_ERROR.fullmatch(error)
        if not match:
            raise ValueError("Unexpected Godot error")
        name, src, dst = match.groups()
        scales = np.array(
            [[float(x) for x in group.split(",")] for group in (src, dst)]
        )
        if scales.shape != (2, 3):
            raise ValueError("Malformed Jolt scale output")
        for i, item in enumerate(remaining):
            expected = [item["original_scale"], item["effective_scale"]]
            if item["body_name"] == name and np.allclose(
                scales, expected, rtol=0, atol=2e-6
            ):
                remaining.pop(i)
                break
        else:
            raise ValueError("Godot reported a different scale or body")
    return len(errors)
