"""Conservative repairs for direct primitive children of individual static bodies."""

import argparse
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial.transform import Rotation

from .convert import DEFAULT_MODE, approximation_counts, convert, export, proxies
from .scene import Snapshot


def same(a, b):
    if a["kind"] != b["kind"] or not np.allclose(a["pos"], b["pos"], atol=1e-4):
        return False
    for key in ("radius", "height", "size"):
        if key in a and not np.allclose(a[key], b[key], atol=1e-4):
            return False
    if a["kind"] == "mesh":
        return False
    r1, r2 = [
        Rotation.from_quat(np.roll(item["quat"], -1)).as_matrix() for item in (a, b)
    ]
    return bool(np.allclose(r1, r2, atol=1e-4) or a["kind"] == "sphere")


def proposed(snapshot, *, invisible_walls=None, ignore_walls=()):
    raw, info = convert(
        snapshot, invisible_walls=invisible_walls, ignore_walls=ignore_walls
    )
    prim = defaultdict(list)
    groups = defaultdict(list)
    bodies = {n["path"] for n in snapshot.doc["nodes"] if n["type"] == "StaticBody3D"}
    for vis in snapshot.doc["visuals"]:
        if vis["visible"]:
            prim[vis["path"].rpartition("/")[0]].append(vis)
    for g in raw:
        groups[g["path"].rpartition("/")[0]].append(g)
    restricted = {
        c["path"].rpartition("/")[0]
        for c in snapshot.doc["colliders"]
        if c["disabled"] or c["layer"] != 1
    }
    # Do not add an inferred collider back where an authored wall was omitted.
    restricted.update(
        c["path"].rpartition("/")[0] for c in info["invisible_walls"]["ignored"]
    )
    out = list(raw)
    edits = []
    for body in sorted(bodies - restricted):
        shapes = groups[body]
        visuals = prim[body]
        if not visuals and shapes:
            edits.append(
                dict(
                    body=body,
                    operation="review_only",
                    reason="no visible direct child; boundary retained",
                )
            )
            continue
        if not visuals or not all(v.get("primitive") for v in visuals):
            continue
        kinds = [v["primitive"]["kind"] for v in visuals]
        reason = None
        if not shapes and len(visuals) == 1:
            reason = "missing static primitive"
        elif len(shapes) == 1 and len(visuals) >= 3 and set(kinds) == {"BoxShape3D"}:
            # Restrict to monotone risers with equal run, common transverse width, same base.
            candidates = [
                proxies(
                    dict(v["primitive"], transform=v["transform"]),
                    snapshot,
                    "components",
                )[0]
                for v in visuals
            ]
            if any(g["kind"] != "box" for g in candidates):
                continue
            pos = np.array([g["pos"] for g in candidates])
            size = np.array([g["size"] for g in candidates])
            axes = np.array(
                [
                    Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
                    for g in candidates
                ]
            )
            if not np.allclose(axes, axes[0]) or not np.isclose(
                abs(axes[0, 2, 1]), 1.0
            ):
                continue
            local = pos @ axes[0]
            k = np.argsort(local[:, 0])
            gaps = np.diff(local[k, 0])
            rises = np.diff(size[k, 1])
            if (
                np.allclose(size[:, [0, 2]], size[0, [0, 2]])
                and np.ptp(local[:, 2]) < 1e-4
                and np.ptp(pos[:, 2] - size[:, 1] * 0.5) < 1e-4
                and np.allclose(gaps, size[0, 0], atol=1e-4)
                and np.allclose(rises, rises[0], atol=1e-4)
                and abs(rises[0]) > 0.02
            ):
                reason = "one collider over monotone visual stair boxes"
        if reason:
            replacement = []
            for v in visuals:
                for g in proxies(
                    dict(v["primitive"], transform=v["transform"]),
                    snapshot,
                    "components",
                ):
                    g.update(
                        path=v["path"],
                        id=f"repair_{len(edits)}_{len(replacement)}",
                        friction=shapes[0]["friction"] if shapes else 0.8,
                        source=v["primitive"]["kind"],
                        layer=1,
                        material_source="inherited" if shapes else "default",
                        approximation=reason,
                    )
                    replacement.append(g)
            out = [g for g in out if g["path"].rpartition("/")[0] != body] + replacement
            edits.append(
                dict(
                    body=body,
                    operation="replace" if shapes else "add",
                    reason=reason,
                    before=[g["id"] for g in shapes],
                    after=[g["id"] for g in replacement],
                )
            )
    replacements = {
        key: edit["after"] for edit in edits for key in edit.get("before", [])
    }
    for row in info["collision_decisions"]:
        ids = row.get("ids", [])
        if ids and all(key in replacements for key in ids):
            row.update(
                status="replaced",
                previous_ids=ids,
                ids=list(
                    dict.fromkeys(value for key in ids for value in replacements[key])
                ),
            )
    info["mesh_warnings"] = [
        w for w in info["mesh_warnings"] if w["id"] not in replacements
    ]
    info.update(
        mode="primitive_repair",
        approximations=approximation_counts(out, DEFAULT_MODE),
        changes=edits,
        exported_shapes=len(out),
        exported_nodes=len({g["path"] for g in out}),
        exported_types=dict(Counter(g["kind"] for g in out)),
    )
    return out, info


if __name__ == "__main__":
    from .walls import add_options

    p = argparse.ArgumentParser()
    add_options(p)
    p.add_argument("source")
    p.add_argument("out")
    a = p.parse_args()
    gs, rep = proposed(
        Snapshot(a.source),
        invisible_walls=a.invisible_walls,
        ignore_walls=a.ignore_wall,
    )
    export(gs, a.out, rep)
