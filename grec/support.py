"""Robot-height, single-storey proxy for a scene with no collision layer.

A conservative occupancy map is useful to test walking, but is not a complete
architectural reconstruction. Original geometry is never modified.
"""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt

from .areas import trigger_visuals
from .convert import box, export
from .scene import NoVisibleGeometry, Snapshot, raycast, write_json


class RouteUnavailable(ValueError):
    """No proposal for this footprint, within the search limits."""


class LargeRegion(RouteUnavailable):
    """A global raster would exceed the memory budget."""


class MissingVisualSupport(RouteUnavailable):
    """No visible surface can propose a height in this selection."""


def floor_candidates(mesh, floor_faces=None):
    # Normals are world-space outward normals, with Godot winding and reflection
    # corrected by Snapshot.visible. Never derive a floor from a downward face.
    up = mesh.face_normals[:, 2] > 0.997
    z = mesh.triangles_center[up, 2]
    if not len(z):
        raise MissingVisualSupport("No upward horizontal surface in this region.")
    bins = np.rint(z * 100).astype(int)
    uniq, ids = np.unique(bins, return_inverse=True)
    areas = np.bincount(ids, weights=mesh.area_faces[up])
    peaks = sorted(zip(uniq.tolist(), areas.tolist()), key=lambda p: -p[1])[:10]
    ranking = {}
    if floor_faces is not None:
        named = np.bincount(ids, weights=mesh.area_faces[up] * floor_faces[up])
        if named.max() >= max(1.0, 0.10 * areas.max()):
            ranking[int(named.argmax())] = "labelled_horizontal_surface"
    # Keep the strongest nearby level (trim/thresholds can also be flat). Try
    # other storeys if the first suggestion fails on the real exported model.
    strong = np.flatnonzero(areas > 0.35 * areas.max())
    while len(strong):
        nearby = strong[uniq[strong] <= uniq[strong[0]] + 15]
        index = int(nearby[areas[nearby].argmax()])
        ranking.setdefault(index, "upward_area_peak")
        strong = strong[len(nearby) :]
    for i in np.argsort(-areas, kind="stable"):
        if areas[i] < 1.0 or len(ranking) >= 6:
            break
        ranking.setdefault(int(i), "secondary_upward_peak")
    weights = mesh.area_faces[up]
    for i, reason in list(ranking.items())[:6]:
        # Tiny bevel triangles should not outvote a broad, level contact patch.
        match = np.flatnonzero(ids == i)
        ordered = match[np.argsort(z[match])]
        cumulative = np.cumsum(weights[ordered])
        middle = np.searchsorted(cumulative, cumulative[-1] / 2)
        yield float(z[ordered[middle]]), reason, peaks


def floor_height(mesh, floor_faces=None):
    return next(floor_candidates(mesh, floor_faces))


def rectangles(mask):
    active = {}
    for i, row in enumerate(np.vstack((mask, np.zeros((1, mask.shape[1]), bool)))):
        spans = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        now = {(int(a), int(b)): active.get((a, b), i) for a, b in spans}
        for (a, b), start in active.items():
            if (a, b) not in now:
                yield a, b, start, i
        active = now


def select_route(free, xx, yy, step, margin=0.60, *, target=None, start_clear=None):
    clear = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * step
    target_depth = None
    if target is not None:
        if target.shape != free.shape or not (target & free).any():
            raise RouteUnavailable("No free cells in the target area")
        target_depth = distance_transform_edt(np.pad(target, 1))[1:-1, 1:-1]
    score = result = None

    def consider(line, xs, ys, depth, yaw, spacing):
        nonlocal score, result
        if depth is not None and not depth.any():
            return
        for a, b in np.flatnonzero(
            np.diff(np.r_[False, line >= margin, False])
        ).reshape(-1, 2):
            if b - a < 2:
                continue
            length = (b - a - 1) * spacing
            rank = (int(b - a), float(line[a:b].mean()))
            first, turn = a, 0.0
            if depth is not None:
                section = depth[a:b]
                if length < 3.0 or not section.any():
                    continue

                # Try either end. The lateral offset is perpendicular to the
                # actual heading, including on the two diagonal families.
                def acceptable(k, angle):
                    return depth[k] == 0 and (
                        start_clear is None or start_clear(xs[k], ys[k], angle)
                    )

                if not acceptable(a, yaw):
                    if not acceptable(b - 1, (yaw + 180.0) % 360.0):
                        continue
                    first, turn = b - 1, 180.0
                rank = (float(section.max()), *rank)
            if score is None or rank > score:
                score = rank
                result = [
                    float(xs[first]),
                    float(ys[first]),
                    (yaw + turn) % 360.0,
                    round(length, 3),
                ]

    for axis, arr in enumerate([clear, clear.T]):
        xs, ys = (xx.T, yy.T) if axis else (xx, yy)
        field = target_depth.T if axis and target is not None else target_depth
        for i, line in enumerate(arr):
            consider(
                line,
                xs[i],
                ys[i],
                field[i] if field is not None else None,
                90.0 * axis,
                step,
            )

    if result is None and target is not None:
        # A corner can provide a clear start when a large target covers both
        # axial starts. Preserve the axial choice when it already works.
        pitch = step * np.sqrt(2.0)
        height, width = clear.shape
        shortest = int(np.ceil(3.0 / pitch)) + 1
        if min(height, width) >= shortest:
            for flip in (False, True):
                arrays = (clear, xx, yy, target_depth)
                if flip:
                    arrays = tuple(m[:, ::-1] for m in arrays)
                for offset in range(shortest - height, width - shortest + 1):
                    consider(
                        *(m.diagonal(offset) for m in arrays),
                        135.0 if flip else 45.0,
                        pitch,
                    )
    if score is None:
        raise RouteUnavailable("No route at the required clearance.")
    return result, clear


MAX_CELLS = 4_000_000


def region_grid(mesh, step, xy_bounds):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Expected a positive grid step")
    if xy_bounds is not None:
        b = np.asarray(xy_bounds, float).reshape(2, 2)
        if not np.isfinite(b).all() or (b[1] <= b[0]).any():
            raise ValueError("Invalid planar bounds")
        xymin, xymax = b
    else:
        xymin = np.floor(mesh.bounds[0, :2] / step) * step
        xymax = mesh.bounds[1, :2]
    n = np.ceil((xymax - xymin) / step)
    if not np.isfinite(n).all() or n.prod() > MAX_CELLS or np.max(n) > MAX_CELLS:
        raise LargeRegion(
            "Search exceeds 4,000,000 cells. Limit it with --xy-bounds X0 Y0 X1 Y1."
        )
    nx, ny = map(int, n)
    if nx == 0 or ny == 0:
        raise RouteUnavailable("No horizontal extent in this selection.")
    xx, yy = np.meshgrid(
        np.arange(nx) * step + xymin[0] + step / 2,
        np.arange(ny) * step + xymin[1] + step / 2,
    )
    return xx, yy, xymin


def search(snap, step, semantic, xy_bounds, roi=None):
    excluded = trigger_visuals(snap)
    bounds = roi
    if xy_bounds is not None:
        b = np.asarray(xy_bounds, float).reshape(2, 2)
        bounds = np.column_stack((b, [-np.inf, np.inf]))
        if roi is not None:
            bounds[0] = np.maximum(bounds[0], roi[0])
            bounds[1] = np.minimum(bounds[1], roi[1])
            if (bounds[0] >= bounds[1]).any():
                raise RouteUnavailable("The route search does not intersect --roi.")
            xy_bounds = bounds[:, :2].ravel()
    elif roi is not None:
        xy_bounds = roi[:, :2].ravel()
    try:
        mesh, ends, names = snap.visual_mesh(bounds, exclude=excluded)
    except NoVisibleGeometry as exc:
        raise MissingVisualSupport(
            "No visible support geometry in this selection."
        ) from exc
    xx, yy, xymin = region_grid(mesh, step, xy_bounds)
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
            for n, mat, _, _ in snap.visible(bounds, exclude=excluded)
        ]
    )
    tags = np.repeat(labels, np.diff(np.r_[0, ends])) if semantic else None
    ny, nx = xx.shape
    # Bound work on a large level even when it has many candidate heights.
    budget = max(1, 2 * MAX_CELLS // xx.size)
    for rank, (floor, reason, peaks) in enumerate(floor_candidates(mesh, tags)):
        if rank >= budget:
            break
        if roi is not None and not roi[0, 2] <= floor <= roi[1, 2]:
            continue
        pts = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, floor + 0.06)))
        d, faces = raycast(mesh, pts, [0.0, 0.0, -1.0])
        surface = (
            (np.abs(d - 0.06) < 0.035)
            & (faces >= 0)
            & (mesh.face_normals[faces, 2] > 0.997)
        ).reshape(xx.shape)
        if not surface.any():
            continue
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
        blocked = obstacle.astype(bool)
        info = dict(
            source=snap.doc["source"],
            source_nodes=sorted(set(names)),
            height=floor,
            selection=reason,
            height_peaks_cm_and_area=peaks,
            xy_bounds=xy_bounds,
            cell_size=step,
            sections=sections,
            grid=[nx, ny],
            support_cells=int(surface.sum()),
            barrier_cells=int(blocked.sum()),
            excluded_trigger_visuals=sorted(excluded),
        )
        yield info, xx, yy, xymin, surface, blocked


def _constrained_choice(free, x, y, height, step, task):
    if task is None:
        return select_route(free, x, y, step)
    excluded, target = task.masks(x, y, height, step)
    return select_route(
        free & ~excluded,
        x,
        y,
        step,
        target=target,
        start_clear=lambda px, py, yaw: task.start_clear(px, py, height, yaw),
    )


def _propose(snap, xy_bounds, roi, step, *, task=None):
    for info, xx, yy, _, surface, blocked in search(snap, step, True, xy_bounds, roi):
        try:
            (x, y, yaw, length), _ = _constrained_choice(
                surface & ~blocked, xx, yy, info["height"], step, task
            )
        except RouteUnavailable:
            continue
        yield [x, y, info["height"], yaw, length], info


def local_windows(snap, shapes, roi, step):
    """Select bounded windows for an implicit search, leaving the model intact."""
    from .convert import bounds
    from .scene import pose

    if not shapes:
        return
    finite = [g for g in shapes if g["kind"] != "plane"]
    if not finite:
        return
    boxes = np.asarray([bounds(g)[:, :2] for g in finite], float)
    low = boxes[:, 0].min(axis=0)
    high = boxes[:, 1].max(axis=0)
    if roi is not None:
        low = np.maximum(low, roi[0, :2])
        high = np.minimum(high, roi[1, :2])
    if not np.isfinite([low, high]).all() or np.any(low >= high):
        return
    # At the default resolution this covers up to four ~40 m windows.
    # Snap origins to the same 4 cm grid across runs and bound their sum.
    side = max(1, int(np.sqrt(MAX_CELLS // 4)) - 1)
    first = np.floor(low / step)
    last = np.ceil(high / step)
    if np.prod(last - first) <= MAX_CELLS // 4:
        yield np.r_[low, high], "collision_bounds"
        return
    width = np.minimum(last - first, side)
    seeds = []
    for node in snap.doc.get("nodes", []):
        if node.get("type") == "CharacterBody3D" and "transform" in node:
            pos = pose(node)[1][:2]
            if np.all(pos >= low) and np.all(pos <= high):
                seeds.append((pos, "actor " + node["path"]))
    area = np.prod(boxes[:, 1] - boxes[:, 0], axis=1)
    largest = np.argsort(-area, kind="stable")
    # Give collision geometry a chance even on maps with many actors.
    seeds = (
        seeds[:2]
        + [
            (boxes[largest[0]].mean(axis=0), "collider " + shapes[largest[0]]["id"]),
            ((low + high) * 0.5, "collision_center"),
        ]
        + seeds[2:]
    )
    seeds.extend(
        (boxes[i].mean(axis=0), "collider " + shapes[i]["id"]) for i in largest[1:]
    )
    used = []
    for point, label in seeds:
        left = np.clip(np.floor(point / step - width / 2), first, last - width)
        if any(
            np.all(np.abs(left - offset) < np.maximum(1, width * 0.35))
            for offset in used
        ):
            continue
        used.append(left)
        yield (
            np.r_[
                np.maximum(left * step, low), np.minimum((left + width) * step, high)
            ],
            label,
        )
        if len(used) == 4:
            break


def _visual_candidates(
    snap, xy_bounds=None, roi=None, step=0.04, *, shapes=None, windows=None, task=None
):
    """Proposals never export a replacement model. The caller screens each line."""
    options = {"task": task} if task is not None else {}
    try:
        yield from _propose(snap, xy_bounds, roi, step, **options)
        return
    except LargeRegion:
        if xy_bounds is not None or shapes is None:
            raise  # Explicit search limits remain authoritative.
    for extent, seed in local_windows(snap, shapes, roi, step):
        window = dict(seed=seed, xy_bounds=extent.tolist(), proposed=0)
        if windows is not None:
            windows.append(window)
        try:
            for line, info in _propose(snap, extent, roi, step, **options):
                window["proposed"] += 1
                yield line, dict(info, window_seed=seed)
        except RouteUnavailable as exc:
            window["reason"] = str(exc)


def collision_candidates(snap, model, shapes, xy_bounds, roi, step, *, task=None):
    """Propose from the topmost collision returns. Never accept from this grid.

    Only the Godot-reference mode may request this fallback. Its final screen
    always remeasures the original Godot world and both authored outputs.
    """
    from .anchor import collision_heights
    from .clearance import envelope
    from .convert import bounds

    if not shapes:
        return
    if xy_bounds is None:
        regions = local_windows(snap, shapes, roi, step)
    else:
        extents = np.asarray(xy_bounds, float).reshape(2, 2).copy()
        if roi is not None:
            extents[0] = np.maximum(extents[0], roi[0, :2])
            extents[1] = np.minimum(extents[1], roi[1, :2])
        if (extents[0] >= extents[1]).any():
            raise RouteUnavailable("No collision search area in this selection.")
        if np.prod(np.ceil((extents[1] - extents[0]) / step)) > MAX_CELLS:
            raise LargeRegion("Search exceeds the grid budget. Restrict --xy-bounds.")
        regions = [(extents.ravel(), "explicit_bounds")]
    top = max(bounds(g)[1, 2] if g["kind"] != "plane" else g["pos"][2] for g in shapes)
    spacing = max(step, 0.10)
    for extent, seed in regions:
        x, y, _ = region_grid(None, spacing, extent)
        origins = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, top + 0.5)])
        hit = collision_heights(model, origins).reshape(x.shape)
        valid = np.isfinite(hit)
        if roi is not None:
            valid &= (hit >= roi[0, 2]) & (hit <= roi[1, 2])
        if not np.any(valid):
            continue
        blocked, _ = envelope(x, y, np.where(valid, hit, 0.0), shapes)
        valid &= ~blocked
        bins, counts = np.unique(np.round(hit[valid], 2), return_counts=True)
        for i in np.argsort(-counts, kind="stable")[:6]:
            mask = valid & (np.abs(hit - bins[i]) < 0.015)
            try:
                (x0, y0, yaw, length), _ = _constrained_choice(
                    mask, x, y, float(bins[i]), spacing, task
                )
            except RouteUnavailable:
                continue
            if length >= 3.0:
                yield (
                    [x0, y0, float(bins[i]), yaw, min(length, 200.0)],
                    dict(
                        selection="collision_rays",
                        window_seed=seed,
                        xy_bounds=list(extent),
                    ),
                )


def suggestion_candidates(
    snap,
    xy_bounds=None,
    roi=None,
    step=0.04,
    *,
    shapes=None,
    windows=None,
    collision_model=None,
    task=None,
):
    try:
        yield from _visual_candidates(
            snap, xy_bounds, roi, step, shapes=shapes, windows=windows, task=task
        )
    except MissingVisualSupport:
        if collision_model is None:
            raise
    if collision_model is not None:
        yield from collision_candidates(
            snap, collision_model, shapes, xy_bounds, roi, step, task=task
        )


def recover(
    snap, out, step=0.04, semantic=True, xy_bounds=None, *, usd_mesh="triangles"
):
    """Opt-in visual-only single-storey reconstruction, independent of route acceptance."""
    levels = search(snap, step, semantic, xy_bounds)
    selected = next(levels, None)
    if selected is None:
        raise RouteUnavailable("No upward support cells to reconstruct.")
    info, xx, yy, xymin, surface, blocked = selected
    floor = info["height"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source_names = info["source_nodes"]
    props = []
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

    try:
        (x, y, yaw, length), clear = select_route(surface & ~blocked, xx, yy, step)
        line = [x, y, floor, yaw, length]
    except RouteUnavailable:
        line = None
        clear = distance_transform_edt(np.pad(surface & ~blocked, 1))[1:-1, 1:-1] * step
    np.savez_compressed(
        out / "support.npz",
        x=xx[0],
        y=yy[:, 0],
        ground=surface,
        blocked=blocked,
        clear=clear,
    )
    info.update(
        method="single_floor_proxy",
        route=line,
        box_count=len(props),
        caution="Local ground and body-height proxy only. No upper storeys or original material physics.",
    )
    export(props, out, info, usd_mesh=usd_mesh)
    if line is not None:
        write_json(out / "candidate.json", line)
    return line


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src")
    parser.add_argument("out")
    parser.add_argument("--step", type=float, default=0.04)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--xy-bounds", nargs=4, type=float)
    args = parser.parse_args()
    line = recover(
        Snapshot(args.src), args.out, args.step, not args.geometry_only, args.xy_bounds
    )
    # Standalone experiments read their proposal here. The main CLI writes
    # model/route.json only after the independent route check has passed.
    if line is not None:
        write_json(Path(args.out) / "route.json", line)
