"""Robot-height, single-storey proxy for a scene with no collision layer.

A conservative occupancy map is useful to test walking, but is not a complete
architectural reconstruction. Original geometry is never modified.
"""

from pathlib import Path
import argparse, re
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
import trimesh
from .scene import Snapshot, raycast, write_json
from .convert import box, export


def floor_height(mesh, floor_faces=None):
    flat = np.abs(mesh.face_normals[:, 2]) > 0.997
    z = mesh.triangles_center[flat, 2]
    if not len(z):
        raise ValueError("no horizontal triangles")
    bins = np.rint(z * 100).astype(int)
    uniq, ids = np.unique(bins, return_inverse=True)
    areas = np.bincount(ids, weights=mesh.area_faces[flat])
    # First strong peak from below. Suppress slab undersides close to the peak.
    low = uniq[areas > 0.35 * areas.max()].min()
    pick = (uniq >= low) & (uniq <= low + 15)
    level = uniq[pick][np.argmax(areas[pick])]
    reason = "low_area_peak"
    if floor_faces is not None:
        # Use semantic evidence only if the labelled, upwards patch is substantial.
        weight = (
            mesh.area_faces[flat] * floor_faces[flat] * (mesh.face_normals[flat, 2] > 0)
        )
        score = np.bincount(ids, weights=weight)
        if score.max() >= max(1.0, 0.10 * areas.max()):
            level = uniq[np.argmax(score)]
            reason = "labelled_horizontal_surface"
    z0 = float(np.median(z[bins == level]))
    return (
        z0,
        reason,
        sorted(zip(uniq.tolist(), areas.tolist()), key=lambda pair: -pair[1])[:10],
    )


def rectangles(mask):
    active = {}
    for i, row in enumerate(np.vstack((mask, np.zeros((1, mask.shape[1]), bool)))):
        spans = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        now = {(int(a), int(b)): active.get((a, b), i) for a, b in spans}
        for (a, b), start in active.items():
            if (a, b) not in now:
                yield a, b, start, i
        active = now


def select_route(free, xx, yy, step, margin=0.60):
    clear = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * step
    score = None
    for axis, arr in enumerate([clear, clear.T]):
        for i, line in enumerate(arr):
            for a, b in np.flatnonzero(
                np.diff(np.r_[False, line >= margin, False])
            ).reshape(-1, 2):
                if b - a < 2:
                    continue
                rank = (int(b - a), float(line[a:b].mean()))
                if score is None or rank > score:
                    score = rank
                    start = (i, a) if axis == 0 else (a, i)
                    result = [
                        float(xx[start]),
                        float(yy[start]),
                        90.0 * axis,
                        round((b - a - 1) * step, 3),
                    ]
    if score is None:
        raise ValueError("no route at chosen clearance")
    return result, clear


def recover(snap, out, step=0.04, semantic=True, xy_bounds=None):
    mesh, ends, names = snap.visual_mesh()
    labels = np.array(
        [
            bool(
                re.search(
                    r"(?:^|[/_ .-])(floor|ground|road|pavement)(?:$|[/_ .-])",
                    " ".join(
                        [n["path"], mat.get("material", ""), mat.get("texture", "")]
                    ).lower(),
                )
            )
            for n, mat, _, _ in snap.visible()
        ]
    )
    tags = np.repeat(labels, np.diff(np.r_[0, ends]))
    floor, reason, peaks = floor_height(mesh, tags if semantic else None)
    xymin = np.floor(mesh.bounds[0, :2] / step) * step
    nx, ny = np.ceil((mesh.bounds[1, :2] - xymin) / step).astype(int)
    if xy_bounds is not None:
        b = np.asarray(xy_bounds, float).reshape(2, 2)
        if (b[1] <= b[0]).any():
            raise ValueError("invalid XY bounds")
        xymin = b[0]
        nx, ny = np.ceil((b[1] - xymin) / step).astype(int)
    if nx * ny > 4_000_000:
        raise ValueError("use a smaller area for this single-floor method")
    xx, yy = np.meshgrid(
        np.arange(nx) * step + xymin[0] + step / 2,
        np.arange(ny) * step + xymin[1] + step / 2,
    )
    pts = np.column_stack([xx.ravel(), yy.ravel(), np.full(nx * ny, floor + 0.06)])
    d, faces = raycast(mesh, pts, [0.0, 0.0, -1.0])
    surface = ((np.abs(d - 0.06) < 0.035) & (faces >= 0)).reshape(ny, nx)
    obstacle = np.zeros_like(xx, dtype=np.uint8)
    sections = []
    for h in [0.06, 0.14, 0.24, 0.35, 0.45, 0.55]:
        lines = trimesh.intersections.mesh_plane(
            mesh, [0.0, 0.0, 1.0], [0.0, 0.0, floor + h]
        )
        xy = np.floor((lines[:, :, :2] - xymin) / step).astype(np.int32)
        if len(xy):
            cv2.polylines(obstacle, list(xy), False, 1, 1)
        sections.append(len(xy))
    # Retain isolated holes: a genuine void should not acquire a ground proxy.
    blocked = obstacle.astype(bool)
    free = surface & ~blocked
    props = []
    source_names = sorted(set(names))
    for key, mask, base, height in [
        ("support", surface, floor - 0.09, 0.09),
        ("barrier", blocked, floor, 0.60),
    ]:
        for a, b, i, j in rectangles(mask):
            center = [
                xymin[0] + 0.5 * (a + b) * step,
                xymin[1] + 0.5 * (i + j) * step,
                base + height / 2,
            ]
            g = box(center, [(b - a) * step, (j - i) * step, height])
            g.update(
                id=f"g{len(props):05}_000",
                path=source_names[0] if len(source_names) == 1 else "visual_union",
                source=key,
                friction=0.8,
                material_source="default",
                approximation="single_floor_proxy",
            )
            props.append(g)
    (x, y, yaw, length), clear = select_route(free, xx, yy, step)
    route = [x, y, floor, yaw, length]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "support.npz",
        x=xx[0],
        y=yy[:, 0],
        ground=surface,
        blocked=blocked,
        clear=clear,
    )
    report = dict(
        source=snap.doc["source"],
        source_nodes=source_names,
        method="single_floor_proxy",
        height=floor,
        selection=reason,
        xy_bounds=xy_bounds,
        height_peaks_cm_and_area=peaks,
        cell_size=step,
        sections=sections,
        route=route,
        grid=[int(nx), int(ny)],
        support_cells=int(surface.sum()),
        barrier_cells=int(blocked.sum()),
        box_count=len(props),
        caution="Local ground and body-height proxy only. No upper storeys or original material physics.",
    )
    export(props, out, report)
    write_json(out / "route.json", route)
    print("proposed route", route)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src")
    parser.add_argument("out")
    parser.add_argument("--step", type=float, default=0.04)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--xy-bounds", nargs=4, type=float)
    args = parser.parse_args()
    recover(
        Snapshot(args.src), args.out, args.step, not args.geometry_only, args.xy_bounds
    )
