"""Vertical body-envelope checks independent of ray origin inside a solid."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .convert import bounds


def envelope(x, y, floor, shapes, low=0.06, high=0.55):
    """Map vertical segments to intersecting convex solids. Hfields are separate support tests.
    For tilted cylinders/capsules use conservative AABBs. Width belongs to route selection.
    """
    result = np.zeros_like(x, dtype=bool)
    pts = np.column_stack([x.ravel(), y.ravel(), floor.ravel()])
    sources = {}
    for g in shapes:
        if g["kind"] == "plane":
            from .boundary import penetrates

            blocked = penetrates(g, pts, low, high)
            if blocked.any():
                result.flat[np.flatnonzero(blocked)] = True
                sources[g["id"]] = int(blocked.sum())
            continue
        if g["kind"] == "hfield":
            continue
        a, b = bounds(g)
        ix = np.flatnonzero(
            (pts[:, 0] >= a[0])
            & (pts[:, 0] <= b[0])
            & (pts[:, 1] >= a[1])
            & (pts[:, 1] <= b[1])
            & (pts[:, 2] + high >= a[2])
            & (pts[:, 2] + low <= b[2])
        )
        if not len(ix):
            continue
        R = Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
        if g["kind"] in ["mesh", "box"]:
            if g["kind"] == "box":
                half = np.array(g["size"]) / 2
                eq = np.column_stack(
                    [np.vstack([np.eye(3), -np.eye(3)]), -np.tile(half, 2)]
                )
            else:
                eq = ConvexHull(np.asarray(g["vertices"])).equations
            normals = eq[:, :3] @ R.T
            coeff = normals[:, 2]
            flat = abs(coeff) < 1e-9
            hit = []
            for off in range(0, len(ix), 1024):
                sub = ix[off : off + 1024]
                d = (pts[sub] - g["pos"]) @ normals.T + eq[:, 3]
                ok = np.all(d[:, flat] <= 1e-8, axis=1)
                l = coeff < -1e-9
                u = coeff > 1e-9
                lo = np.max(-d[:, l] / coeff[l], axis=1, initial=low)
                hi = np.min(-d[:, u] / coeff[u], axis=1, initial=high)
                hit.extend(sub[ok & (lo <= hi + 1e-8)])
            ix = np.asarray(hit, dtype=int)
        elif g["kind"] == "cylinder" and abs(R[2, 2]) > 0.99999:
            ix = ix[
                np.linalg.norm(pts[ix, :2] - np.asarray(g["pos"])[:2], axis=1)
                <= g["radius"]
            ]
        elif g["kind"] == "sphere":
            diff = pts[ix] - g["pos"]
            diff[:, 2] += np.clip(-diff[:, 2], low, high)
            ix = ix[np.linalg.norm(diff, axis=1) <= g["radius"]]
        if len(ix):
            result.flat[ix] = True
            sources[g["id"]] = int(len(ix))
    return result, sources
