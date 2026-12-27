"""Offline signed distances between Go2 primitives and static analytic regions.

The query model contains no dynamics, assets, actuators or contact response.
Its pose buffers are separate from the model that produced the trajectory.
"""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np


def boxes_overlap(pa, ra, sa, pb, rb, sb):
    """Closed OBBs via the 3 + 3 face normals and 9 edge cross products.

    MuJoCo 3.9 can return a zero signed distance on separated boxes near
    a face. Use explicit projections for this pair, without solver margins.
    """
    cross = np.cross(ra.T[:, None], rb.T[None, :]).reshape(-1, 3)
    axes = np.vstack([ra.T, rb.T, cross])
    length = np.linalg.norm(axes, axis=1)
    mask = length > 1.0e-12
    axes = axes[mask] / length[mask, None]
    separation = (
        np.abs(axes @ (pb - pa)) - np.abs(axes @ ra) @ sa - np.abs(axes @ rb) @ sb
    )
    return bool(np.all(separation <= 1.0e-10))


def _fmt(values):
    return " ".join(format(float(x), ".17g") for x in values)


def _size(v):
    if v["kind"] == "box":
        return np.asarray(v["size"]) * 0.5
    if v["kind"] == "sphere":
        return [v["radius"]]
    if v["kind"] in ("cylinder", "capsule"):
        return [v["radius"], 0.5 * v["height"]]
    raise ValueError("Expected an analytic trigger shape")


class BodySensor:
    """One independent primitive query per active shape, in simulation axes."""

    def __init__(self, parts, tasks):
        if not tasks or not 0 < len(parts) <= 30:
            raise ValueError("Expected sensors and up to 30 robot shapes")
        root = ET.Element("mujoco")
        ET.SubElement(ET.SubElement(root, "option"), "flag", nativeccd="enable")
        world = ET.SubElement(root, "worldbody")

        def add(kind, size, **args):
            ET.SubElement(
                world,
                "geom",
                type=kind,
                size=_fmt(size),
                contype="0",
                conaffinity="0",
                **args,
            )

        for p in parts:
            if p["kind"] not in ("sphere", "cylinder", "box"):
                raise ValueError("Expected a Go2 sphere, cylinder or box")
            add(p["kind"], p["size"])
        self.zones = []
        self.tasks = tasks
        for k, task in enumerate(tasks):
            for v in task.shapes:
                kind = v["kind"]
                if kind == "capsule" and v["height"] == 0:
                    kind = "sphere"
                add(
                    kind,
                    _size(dict(v, kind=kind)),
                    pos=_fmt(v["pos"]),
                    quat=_fmt(v["quat"]),
                )
                self.zones.append(k)
        self.n = len(parts)
        self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mj.MjData(self.m)
        mj.mj_forward(self.m, self.d)

    def _overlap(self, j, k):
        if self.m.geom_type[j] == self.m.geom_type[k] == mj.mjtGeom.mjGEOM_BOX:
            return boxes_overlap(
                self.d.geom_xpos[j],
                self.d.geom_xmat[j].reshape(3, 3),
                self.m.geom_size[j],
                self.d.geom_xpos[k],
                self.d.geom_xmat[k].reshape(3, 3),
                self.m.geom_size[k],
            )
        dist = mj.mj_geomDistance(self.m, self.d, j, k, 0.001, None)
        if not np.isfinite(dist):
            raise ValueError("Invalid primitive distance")
        return dist <= 0.0

    def measure(self, base, positions, rotations):
        """Return a per-area bitset at one frame. Bit 0 is the base point."""
        base = np.asarray(base, np.float64)
        positions = np.asarray(positions, np.float64)
        rotations = np.asarray(rotations, np.float64)
        if (
            base.shape != (3,)
            or positions.shape != (self.n, 3)
            or rotations.shape not in ((self.n, 9), (self.n, 3, 3))
            or not all(np.isfinite(v).all() for v in (base, positions, rotations))
        ):
            raise ValueError("Incomplete or non-finite pose data")
        self.d.geom_xpos[: self.n] = positions
        self.d.geom_xmat[: self.n] = rotations.reshape(self.n, 9)
        flags = [int(any(test(base) for test in task.volumes)) for task in self.tasks]
        for idx, k in enumerate(self.zones, self.n):
            delta = positions - self.d.geom_xpos[idx]
            limit = self.m.geom_rbound[: self.n] + self.m.geom_rbound[idx]
            possible = np.flatnonzero(
                np.einsum("ij,ij->i", delta, delta) <= (limit + 1.0e-9) ** 2
            )
            for j in possible:
                if self._overlap(int(j), idx):
                    flags[k] |= 2 << int(j)
        return flags
