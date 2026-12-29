"""Convex tiles for a complete, thin triangulated height grid with a bounded underside.

A cell has two possible diagonals. A single convex piece only has the source
upper surface if its authored diagonal is the higher of the two. The other
diagonal becomes the lower face. Their largest height difference is at the
center. Split reversed or over-budget cells into two vertical triangular prisms.
"""

import numpy as np

BACKING = 0.020
MAX_DEPTH = 0.040
MAX_CELLS = 20000


def topology(n):
    upper = [[0, 1, 2]] if n == 3 else [[0, 1, 2], [0, 2, 3]]
    lower = [[5, 4, 3]] if n == 3 else [[5, 4, 7], [5, 7, 6]]
    sides = []
    for i in range(n):
        j = (i + 1) % n
        sides.extend([[i, i + n, j + n], [i, j + n, j]])
    return np.asarray(upper + lower + sides, dtype=np.int32)


FACES = {n: topology(n) for n in (3, 4)}


def wedge(top, flipped=False):
    offset = top[0]
    v = top - offset
    if flipped:
        v[:, :2] *= -1
    # Snap numerical zero only. Assets share a mesh only for byte-identical
    # formatted vertices and faces. Placement and orientation remain per geom.
    v[v == 0] = 0.0
    return dict(
        kind="mesh",
        pos=offset,
        quat=[0.0, 0.0, 0.0, 1.0] if flipped else [1.0, 0.0, 0.0, 0.0],
        vertices=np.vstack([v, v - [0.0, 0.0, BACKING]]),
        faces=FACES[len(top)],
        approximation="bounded_grid",
        depth_mm=1000 * BACKING,
    )


def tiles(field):
    from .convert import box
    from .support import rectangles

    grid = np.asarray(field["grid"]) + field["pos"][2]
    if not np.isfinite(grid).all() or grid.ndim != 2 or min(grid.shape) < 2:
        raise ValueError("incomplete lattice")
    ny, nx = np.asarray(grid.shape) - 1
    if nx * ny > MAX_CELLS:
        raise ValueError("split terrain above 20000 cells")
    width, height, _ = field["size"]
    if not (width / nx >= 0.012 and height / ny >= 0.012):
        raise ValueError("sub-centimetre grid")
    x = np.linspace(-0.5 * width, 0.5 * width, nx + 1) + field["pos"][0]
    y = np.linspace(-0.5 * height, 0.5 * height, ny + 1) + field["pos"][1]
    cells = np.lib.stride_tricks.sliding_window_view(grid, (2, 2))
    flat = np.ptp(cells, axis=(-2, -1)) == 0
    output = []
    for a, b, c, d in rectangles(flat):
        g = box(
            [(x[a] + x[b]) / 2, (y[c] + y[d]) / 2, grid[c, a] - 0.5 * BACKING],
            [x[b] - x[a], y[d] - y[c], BACKING],
        )
        g.update(approximation="bounded_grid", depth_mm=BACKING * 1000)
        output.append(g)
    nflat = len(output)
    gap = 0.5 * (
        cells[:, :, 0, 0] + cells[:, :, 1, 1] - cells[:, :, 1, 0] - cells[:, :, 0, 1]
    )
    merged = (gap >= 0) & (gap <= MAX_DEPTH - BACKING) & ~flat
    for j, i in zip(*np.nonzero(~flat)):
        top = np.array(
            [
                [x[i], y[j], grid[j, i]],
                [x[i + 1], y[j], grid[j, i + 1]],
                [x[i + 1], y[j + 1], grid[j + 1, i + 1]],
                [x[i], y[j + 1], grid[j + 1, i]],
            ]
        )
        if merged[j, i]:
            output.append(wedge(top))
        else:
            output.append(wedge(top[:3]))
            output.append(wedge(top[[2, 3, 0]], flipped=True))
    nm = int(merged.sum())
    npair = int((~(flat | merged)).sum())
    assert int(flat.sum()) + nm + npair == nx * ny
    assert len(output) == nflat + nm + 2 * npair
    return output, dict(
        method="bounded_grid",
        cells=int(nx * ny),
        flat_cells=int(flat.sum()),
        flat_boxes=nflat,
        ridge_cells=nm,
        split_cells=npair,
        geoms=len(output),
        maximum_fill_m=float(BACKING + gap[merged].max(initial=0.0)),
    )
