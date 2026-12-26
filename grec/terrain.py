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
    amplitude = max(float(np.ptp(elev)), 0.001)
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
