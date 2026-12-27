"""Read detached Godot snapshots in metres. Store output in right-handed Z up."""

import json
from pathlib import Path

import numpy as np
import trimesh

C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


class NoVisibleGeometry(ValueError):
    """No renderable triangles survived the requested selection."""


def pose(node):
    x = np.asarray(node["transform"], dtype=float)
    return C @ x[:3].T, C @ x[3]


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
        + "\n"
    )


class Snapshot:
    def __init__(self, root):
        self.root = Path(root)
        self.doc = json.loads((self.root / "scene.json").read_text())
        if self.doc["schema"] != "grec.scene/1":
            raise ValueError("unknown scene schema")
        self.buf = (self.root / "buffers.bin").read_bytes()

    def read(self, ref, cols=3, dt="<f4"):
        start, n = map(int, ref)
        if (
            min(start, n) < 0
            or start + n > len(self.buf)
            or n % (cols * np.dtype(dt).itemsize)
        ):
            raise ValueError("invalid buffer span")
        return np.frombuffer(self.buf, dt, n // np.dtype(dt).itemsize, start).reshape(
            -1, cols
        )

    def visible(self, bounds=None, *, exclude=(), overlays=None):
        for node in self.doc["visuals"]:
            if not node["visible"] or node["path"] in exclude:
                continue
            a, t = pose(node)
            for part in self.doc["meshes"][node["mesh"]]["surfaces"]:
                override = node.get("surface_materials", {}).get(
                    str(part.get("surface"))
                )
                if override is not None:
                    # A replacement material must not inherit the original texture.
                    part = {
                        key: part[key]
                        for key in ("surface", "v", "f", "uv")
                        if key in part
                    }
                    part.update(override)
                overlay = (overlays or {}).get((node["path"], part.get("surface")))
                if overlay is not None:
                    # Render-only UV seams. Physics and route checks always
                    # read the original snapshot without optional overlays.
                    part = dict(
                        surface=part["surface"],
                        texture=overlay["texture"],
                        rgba=[1.0, 1.0, 1.0, 1.0],
                        uv2=overlay["uv"],
                    )
                    v = overlay["vertices"] @ a.T + t
                else:
                    v = self.read(part["v"]) @ a.T + t
                if not len(v):
                    continue
                if bounds is not None and (
                    (v.max(0) < bounds[0]).any() or (v.min(0) > bounds[1]).any()
                ):
                    continue
                f = (
                    overlay["faces"]
                    if overlay is not None
                    else self.read(part["f"], 3, "<i4")
                    if "f" in part
                    else np.arange(len(v)).reshape(-1, 3)
                )
                # Godot uses clockwise front faces. Mirror once for negative scales.
                if np.linalg.det(a) > 0:
                    f = f[:, ::-1]
                if bounds is not None:
                    q = v[f]
                    keep = ((q.max(1) >= bounds[0]) & (q.min(1) <= bounds[1])).all(1)
                    f = f[keep]
                if len(f):
                    yield node, part, v, f

    def visual_mesh(self, bounds=None, *, exclude=()):
        vs, fs, ends, names = [], [], [], []
        total = 0
        for node, part, v, f in self.visible(bounds, exclude=exclude):
            vs.append(v)
            fs.append(f + total)
            total += len(v)
            ends.append(len(f))
            names.append(node["path"])
        if not vs:
            raise NoVisibleGeometry("No visible geometry")
        return (
            trimesh.Trimesh(np.vstack(vs), np.vstack(fs), process=False),
            np.cumsum(ends),
            names,
        )


def raycast(mesh, origins, dirs):
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    ray = RayMeshIntersector(mesh)
    dirs = np.broadcast_to(np.array(dirs, float), np.shape(origins)).copy()
    face = ray.intersects_first(np.array(origins, float), dirs)
    tri = mesh.triangles[face]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.sum((tri[:, 0] - origins) * normal, axis=1) / np.sum(
            dirs * normal, axis=1
        )
    d[face < 0] = np.nan
    return d, face
