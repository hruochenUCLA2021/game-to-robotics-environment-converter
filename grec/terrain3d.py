"""Export continuous Terrain3D regions including the original diagonal and hole mask.

X and Z refer to *Godot* grid indices in this file. Samples increase east/south.
A region stores N samples, not N+1. Join sources before tiling so seams are shared.
"""

from pathlib import Path
import argparse, json
import numpy as np
from . import terrain
from .convert import hull, export
from .scene import write_json


class Regions:
    def __init__(self, folder):
        root = Path(folder)
        rows = json.loads((root / "regions.json").read_text())
        sizes = set((r["n"], r["spacing"]) for r in rows)
        if len(sizes) != 1:
            raise ValueError("mixed resolutions")
        n, self.spacing = sizes.pop()
        xi = [r["col"] * n for r in rows]
        zi = [r["row"] * n for r in rows]
        self.x0 = min(xi)
        self.z0 = min(zi)
        self.h = np.full((max(zi) + n - self.z0, max(xi) + n - self.x0), np.nan, "f")
        self.void = np.ones_like(self.h, dtype=bool)
        self.regions = rows
        for x, z, r in zip(xi, zi, rows):
            ar = np.fromfile(root / (r["file"] + ".bin"), "<f4").reshape(2, n, n)
            index = np.s_[z - self.z0 : z - self.z0 + n, x - self.x0 : x - self.x0 + n]
            self.h[index] = ar[0]
            self.void[index] = ~np.isfinite(ar[0]) | ((ar[1].view("<u4") & 4) != 0)

    def extent(self):
        return (
            self.x0,
            self.z0,
            self.x0 + self.h.shape[1] - 1,
            self.z0 + self.h.shape[0] - 1,
        )

    def section(self, rect):
        x, z, u, w = rect
        if not (
            self.x0 <= x < u < self.x0 + self.h.shape[1]
            and self.z0 <= z < w < self.z0 + self.h.shape[0]
        ):
            raise ValueError("region out of bounds")
        ix = np.s_[z - self.z0 : w - self.z0 + 1, x - self.x0 : u - self.x0 + 1]
        return self.h[ix], self.void[ix]


def build(reg, rect, limit=256):
    """Quadtree over sample cells, preserving any remaining triangle at hole edges."""
    shapes = []
    count = 0
    edge = 0
    vs = reg.spacing
    if limit < 1:
        raise ValueError("tile size must be positive")

    def add(g, x, z, u, w):
        g.update(
            id=f"tile_{len(shapes):05}",
            path=f"grid[{x},{z}:{u},{w}]",
            source="Terrain3D",
            layer=1,
            friction=0.8,
            material_source="default",
        )
        shapes.append(g)

    def split(x, z, u, w):
        nonlocal count, edge
        h, mask = reg.section((x, z, u, w))
        if mask.all():
            return
        # Clip fully empty fringe before splitting; it cannot carry a triangle.
        # This prevents a thin invalid border from creating thousands of tiny fields.
        if mask.any() and min(h.shape) > 1:
            rows = np.flatnonzero(~mask.all(axis=1))
            cols = np.flatnonzero(~mask.all(axis=0))
            if len(rows) < 2 or len(cols) < 2:
                return
            if rows[0] or cols[0] or cols[-1] < u - x or rows[-1] < w - z:
                split(
                    int(x + cols[0]),
                    int(z + rows[0]),
                    int(x + cols[-1]),
                    int(z + rows[-1]),
                )
                return
        if not mask.any() and max(u - x, w - z) <= limit:
            # A +90 degree yaw changes the native SW-NE diagonal to Terrain3D's NW-SE.
            g = terrain.heightfield(
                np.arange(z, w + 1) * vs,
                np.arange(x, u + 1) * vs,
                h[::-1, ::-1].T.astype("d"),
            )
            g["pos"][:2] = [(x + u) * vs / 2, -(z + w) * vs / 2]
            g["quat"] = [2**-0.5, 0.0, 0.0, 2**-0.5]
            add(g, x, z, u, w)
            count += 2 * (u - x) * (w - z)
            return
        if u - x == 1 and w - z == 1:
            points = np.array(
                [
                    [x * vs, -z * vs, h[0, 0]],
                    [u * vs, -z * vs, h[0, 1]],
                    [x * vs, -w * vs, h[1, 0]],
                    [u * vs, -w * vs, h[1, 1]],
                ]
            )
            for sel in [[0, 3, 2], [0, 1, 3]]:
                if mask.ravel()[sel].any():
                    continue
                tri = points[sel]
                g = hull(np.vstack([tri, tri - [0.0, 0.0, 0.05]]))
                g["approximation"] = "hole_boundary_prism_5cm"
                add(g, x, z, u, w)
                edge += 1
                count += 1
            return
        if u - x >= w - z:
            a = (x + u) // 2
            split(x, z, a, w)
            split(a, z, u, w)
        else:
            b = (z + w) // 2
            split(x, z, u, b)
            split(x, b, u, w)

    split(*rect)
    h, mask = reg.section(rect)
    ok = ~mask
    expected = int(
        (ok[:-1, :-1] & ok[1:, 1:] & ok[1:, :-1]).sum()
        + (ok[:-1, :-1] & ok[1:, 1:] & ok[:-1, 1:]).sum()
    )
    if count != expected:
        raise ValueError(f"wrong triangle count {count} vs {expected}")
    return shapes, dict(
        source="Terrain3D",
        grid_bounds=rect,
        n_samples=h.size,
        holes=int(mask.sum()),
        spacing_m=vs,
        active_triangles=count,
        edge_prisms=edge,
        n_shapes=len(shapes),
        terrain_only=True,
        tile_cells=limit,
        regions=reg.regions,
    )


def probe_set(reg, rect, count=2048):
    """Generate target heights and hole flags once for all three independent readers."""
    x, z, u, w = rect
    h, mask = reg.section(rect)
    samples = np.random.default_rng(1701).uniform([x, z], [u, w], (count, 2))
    # Include every grid boundary, fixed cell interior samples, and hole neighbourhoods.
    iz, ix = np.where(mask)
    if len(ix):
        near = np.column_stack([x + ix, z + iz])
        near = np.vstack([near + [0.25, 0.75], near + [0.75, 0.25]])
        samples = np.vstack([samples, near[(near[:, 0] < u) & (near[:, 1] < w)]])
    if h.size > 4000:
        for border in sorted(set(r["row"] * r["n"] for r in reg.regions)):
            if z < border < w:
                for side in [-0.001, 0.0, 0.001]:
                    samples = np.vstack(
                        [
                            samples,
                            np.column_stack(
                                [
                                    np.linspace(x + 0.2, u - 0.2, 128),
                                    np.full(128, border + side),
                                ]
                            ),
                        ]
                    )
    a, b = (samples - [x, z]).T
    i = a.astype(int)
    j = b.astype(int)
    dx = a - i
    dz = b - j
    lo = h[j, i]
    hi = h[j + 1, i + 1]
    side = np.where(dx > dz, h[j, i + 1], h[j + 1, i])
    ref = (1 - np.maximum(dx, dz)) * lo + np.minimum(dx, dz) * hi + abs(dx - dz) * side
    valid = ~(
        mask[j, i]
        | mask[j + 1, i + 1]
        | np.where(dx > dz, mask[j, i + 1], mask[j + 1, i])
    )
    top = float(np.nanmax(h)) + 10.0
    pts = np.column_stack(
        [
            samples[:, 0] * reg.spacing,
            -samples[:, 1] * reg.spacing,
            np.full(len(samples), top),
        ]
    )
    return pts, ref, valid, top


def verify(reg, rect, out, count=2048):
    import mujoco as mj
    import trimesh
    from .scene import raycast
    from pxr import Usd, UsdGeom

    pts, ref, valid, top = probe_set(reg, rect, count)
    m = mj.MjModel.from_xml_path(str(out / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    ray = np.array([0.0, 0.0, -1.0])
    gid = np.empty(1, np.int32)
    mj_dist = np.array([mj.mj_ray(m, d, q, ray, None, 1, -1, gid) for q in pts])
    stage = Usd.Stage.Open(str(out / "scene.usdc"))
    usd_dist = np.full(len(pts), np.nan)
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        shape = UsdGeom.Mesh(prim)
        v = np.asarray(shape.GetPointsAttr().Get(), float)
        f = np.asarray(shape.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        t = np.array(cache.GetLocalToWorldTransform(prim)).T
        v = v @ t[:3, :3].T + t[:3, 3]
        which = (
            (pts[:, :2] >= v[:, :2].min(0) - 0.0001)
            & (pts[:, :2] <= v[:, :2].max(0) + 0.0001)
        ).all(1)
        if which.any():
            ranges, _ = raycast(trimesh.Trimesh(v, f, process=False), pts[which], ray)
            usd_dist[which] = np.fmin(usd_dist[which], ranges)
    result = dict(n=len(pts), expected_holes=int((~valid).sum()), uniform_n=count)
    for key, dist in [("mjcf", mj_dist), ("usd_mesh", usd_dist)]:
        hit = np.isfinite(dist) & (dist >= 0)
        err = np.abs((top - dist - ref)[hit & valid]) * 1000
        result[key] = dict(
            missed=int((valid & ~hit).sum()),
            filled_holes=int((~valid & hit).sum()),
            p95_mm=float(np.percentile(err, 95)),
            max_mm=float(err.max()),
            above_cm=int((err > 10).sum()),
        )
    write_json(out / "check.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("out", type=Path)
    parser.add_argument("--rect", nargs=4, type=int)
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    reg = Regions(args.source)
    rect = args.rect or reg.extent()
    gs, report = build(reg, rect, args.tile)
    export(gs, args.out, report)
    if args.verify:
        verify(reg, rect, args.out)
