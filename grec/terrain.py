"""Single-valued grid detection. Reject holes, stacked layers or irregular sampling."""

import numpy as np


def heightfield(x, y, elev):
    x = np.asarray(x)
    y = np.asarray(y)
    elev = np.asarray(elev)
    if elev.shape != (len(y), len(x)) or not np.isfinite(elev).all():
        raise ValueError("incomplete height field")
    for v in [x, y]:
        if (
            len(v) < 2
            or v[1] <= v[0]
            or not np.allclose(np.diff(v), v[1] - v[0], atol=1e-5)
        ):
            raise ValueError("irregular heightfield axis")
    lo = float(elev.min())
    amplitude = float(np.ptp(elev)) or 0.001
    return dict(
        kind="hfield",
        pos=[float((x[0] + x[-1]) / 2), float((y[0] + y[-1]) / 2), lo],
        size=[float(np.ptp(x)), float(np.ptp(y)), amplitude],
        quat=[1.0, 0.0, 0.0, 0.0],
        grid=elev - lo,
        approximation="regular_grid",
    )


def identify(v):
    if len(v) < 96:
        return None
    x, i = np.unique(v[:, 0], return_inverse=True)
    y, j = np.unique(v[:, 1], return_inverse=True)
    if min(len(x), len(y)) < 3 or len(v) != 6 * (len(x) - 1) * (len(y) - 1):
        return None
    z = np.full((len(y), len(x)), np.nan)
    z[j, i] = v[:, 2]
    if not np.isfinite(z).all() or np.max(np.abs(z[j, i] - v[:, 2])) > 1e-5:
        return None
    f = i.reshape(-1, 3)
    g = j.reshape(-1, 3)
    if not (np.all(np.ptp(f, axis=1) == 1) and np.all(np.ptp(g, axis=1) == 1)):
        return None
    cell = g.min(1) * (len(x) - 1) + f.min(1)
    if not np.all(np.bincount(cell, minlength=(len(x) - 1) * (len(y) - 1)) == 2):
        return None
    # Each original triangle must contain the lower left to upper right diagonal.
    if not np.all(np.ptp(f + g, axis=1) == 2):
        raise ValueError(
            "height grid uses a different or inconsistent triangle diagonal"
        )
    corner = f + g - f.min(1)[:, None] - g.min(1)[:, None]
    side = ((corner == 1) & (f > f.min(1)[:, None])).any(1)
    if not np.all(np.bincount(cell, weights=side) == 1):
        raise ValueError("duplicate terrain triangles")
    return heightfield(x, y, z)


def mesh(g):
    z = np.asarray(g["grid"])
    ny, nx = z.shape
    xs, ys = np.meshgrid(
        np.linspace(-0.5, 0.5, nx) * g["size"][0],
        np.linspace(-0.5, 0.5, ny) * g["size"][1],
    )
    v = np.column_stack([xs.ravel(), ys.ravel(), z.ravel()])
    ll = np.arange(nx * ny).reshape(ny, nx)[:-1, :-1].ravel()
    f = np.vstack(
        [
            np.column_stack([ll, ll + 1, ll + nx + 1]),
            np.column_stack([ll, ll + nx + 1, ll + nx]),
        ]
    )
    return v, f


def _regular_axis(values):
    """Group nearly coincident coordinates without moving a sample over 6 mm."""
    tol = 0.006
    order = np.argsort(values)
    labels = np.empty(len(values), int)
    labels[order] = np.r_[0, np.cumsum(np.diff(values[order]) > 2 * tol)]
    n = labels.max() + 1
    if n < 3:
        return None
    a, b = (np.median(values[labels == k]) for k in (0, n - 1))
    axis = np.linspace(a, b, n)
    if np.max(abs(values - axis[labels])) > min(tol, 0.05 * (axis[1] - axis[0])):
        return None
    return axis, labels


def patch_tiles(part):
    """Reconstruct gently sloping indexed sheets after sub-centimetre XY drift.

    Admit at most one sample at each lattice point. Both triangle orientations
    and the occupancy of every cell must be recoverable from the source indices.
    Empty cells remain empty. A single authored triangle gets a thin prism.
    """
    if len(part.faces) < 32 or part.is_watertight:
        return None
    n = part.face_normals[:, 2]
    if not ((n > 0.98).all() or (n < -0.98).all()):
        return None
    x = _regular_axis(part.vertices[:, 0])
    y = _regular_axis(part.vertices[:, 1])
    if x is None or y is None:
        return None
    xs, ix = x
    ys, iy = y
    nx, ny = len(xs), len(ys)
    if nx * ny > 2_000_000 or len(np.unique(iy * nx + ix)) != len(ix):
        return None
    fx, fy = ix[part.faces], iy[part.faces]
    if not ((np.ptp(fx, axis=1) == 1) & (np.ptp(fy, axis=1) == 1)).all():
        return None
    i, j = fx.min(axis=1), fy.min(axis=1)
    # Corner IDs 0..3. A triangle identifies the only corner it omits.
    omitted = 6 - ((fx - i[:, None]) + 2 * (fy - j[:, None])).sum(1)
    if (omitted < 0).any() or (omitted > 3).any():
        raise ValueError("invalid height triangle")
    cell = j * (nx - 1) + i
    if len(np.unique(cell * 4 + omitted)) != len(cell):
        raise ValueError("duplicate height triangles")
    flags = np.zeros((ny - 1, nx - 1), np.uint8)
    np.bitwise_or.at(flags, (j, i), (1 << omitted).astype(np.uint8))
    if not np.isin(flags, [0, 1, 2, 4, 8, 6, 9]).all():
        raise ValueError("overlapping height triangles")
    from .convert import hull
    from .support import rectangles

    z = np.full((ny, nx), np.nan)
    z[iy, ix] = part.vertices[:, 2]
    xy = np.column_stack([xs[ix], ys[iy]])
    maximum = float(np.linalg.norm(xy - part.vertices[:, :2], axis=1).max() * 1000)
    result = []
    for pattern in (6, 9):
        for a, b, c, d in rectangles(flags == pattern):
            if len(result) >= 256:
                raise ValueError("height patch exceeds tile budget")
            grid = z[c : d + 1, a : b + 1]
            if pattern == 6:
                g = heightfield(xs[a : b + 1], ys[c : d + 1], grid)
            else:
                # A quarter turn changes the local diagonal in both backends.
                g = heightfield(ys[c : d + 1], xs[a : b + 1], grid[:, ::-1].T)
                g["pos"][:2] = [(xs[a] + xs[b]) / 2, (ys[c] + ys[d]) / 2]
                g["quat"] = [2**-0.5, 0.0, 0.0, 2**-0.5]
            g.update(
                approximation="indexed_grid",
                max_xy_shift_mm=maximum,
                source_triangles=int(2 * (d - c) * (b - a)),
            )
            result.append(g)

    isolated = np.flatnonzero(np.isin(flags[j, i], [1, 2, 4, 8]))
    if len(result) + len(isolated) > 256:
        raise ValueError("height patch exceeds tile budget")
    snapped = np.column_stack([xy, part.vertices[:, 2]])
    for k in isolated:
        tri = snapped[part.faces[k]]
        shift = np.array([0.0, 0.0, 0.002])
        g = hull(np.vstack([tri - shift, tri + shift]))
        g.update(
            approximation="indexed_boundary_prism_4mm",
            max_xy_shift_mm=maximum,
            source_triangles=1,
        )
        result.append(g)
    if sum(g["source_triangles"] for g in result) != len(part.faces):
        raise ValueError("height patch coverage mismatch")
    return result
