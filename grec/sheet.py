"""Opt-in resampling of large, non-layered collision sheets, with explicit hole and fit reports."""

import argparse
from pathlib import Path
import numpy as np
import trimesh
from .terrain3d import Regions, build
from .scene import Snapshot, pose, raycast
from .convert import convert, export


def candidate(snap, c):
    if (
        c["body"] != "StaticBody3D"
        or c["disabled"]
        or c["kind"] != "ConcavePolygonShape3D"
    ):
        return None
    if c["points"][1] // 36 < 1500:
        return None
    a, t = pose(c)
    v = snap.read(c["points"]) @ a.T + t
    if np.min(np.ptp(v, axis=0)[:2]) < 2:
        return None
    m = trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=False)
    if np.min(abs(m.face_normals[:, 2])) < 0.94:
        return None
    projected = np.sum(m.area_faces * abs(m.face_normals[:, 2])) / np.prod(
        m.extents[:2]
    )
    if not 0.8 < projected <= 1.0001:
        return None
    return m


def resample(mesh, spacing):
    lo = np.floor(mesh.bounds[0, :2] / spacing).astype(int)
    hi = np.ceil(mesh.bounds[1, :2] / spacing).astype(int)
    if np.prod(hi - lo + 1) > 3000000:
        raise ValueError("sheet exceeds sample budget")
    x, y = np.meshgrid(
        np.arange(lo[0], hi[0] + 1) * spacing, np.arange(hi[1], lo[1] - 1, -1) * spacing
    )
    top = mesh.bounds[1, 2] + 1
    pts = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, top)))
    heights, hit = raycast(mesh, pts, [0.0, 0.0, -1.0])
    # Detect overlapping decks rather than merging them into the upper level.
    bottom = mesh.bounds[0, 2] - 1
    pts[:, 2] = bottom
    depth, idx = raycast(mesh, pts, [0.0, 0.0, 1.0])
    layered = abs((top - heights) - (bottom + depth)) > 0.005
    if layered.any():
        raise ValueError(f"overlapping decks at {layered.sum()} samples")
    r = Regions.__new__(Regions)
    r.regions = []
    r.spacing = spacing
    r.x0 = int(lo[0])
    r.z0 = int(-hi[1])
    r.h = (top - heights).reshape(x.shape)
    r.void = ~np.isfinite(r.h)
    return build(r, r.extent(), limit=256)


def repair(src, out, spacing=0.1):
    s = Snapshot(src)
    out = Path(out)
    groups, report = convert(s)
    changes = []
    for i, c in enumerate(s.doc["colliders"]):
        if not c["layer"] & 1:
            continue
        mesh = candidate(s, c)
        if mesh is None:
            continue
        if any(g["kind"] == "hfield" and g["path"] == c["path"] for g in groups):
            continue
        pieces, meta = resample(mesh, spacing)
        if not pieces:
            continue
        for j, g in enumerate(pieces):
            g["patch"] = g["path"]
            g["id"] = f"s{i:05}_{j:05}"
            g["path"] = c["path"]
            g["friction"] = c.get("friction", 0.8)
            g["layer"] = c["layer"]
            g["source"] = "resampled_sheet"
        groups = [g for g in groups if g["path"] != c["path"]] + pieces
        changes.append(
            dict(
                path=c["path"], area=mesh.area, topology=meta, triangles=len(mesh.faces)
            )
        )
    if not changes:
        raise ValueError("no eligible input sheets")
    from collections import Counter

    report.update(
        changes=changes,
        mode="sheet-resample",
        exported_shapes=len(groups),
        exported_types=dict(Counter(g["kind"] for g in groups)),
        approximations=dict(
            Counter(g["approximation"] for g in groups if "approximation" in g)
        ),
    )
    export(groups, out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot")
    p.add_argument("out")
    p.add_argument("--spacing", type=float, default=0.1)
    args = p.parse_args()
    repair(args.snapshot, args.out, args.spacing)
