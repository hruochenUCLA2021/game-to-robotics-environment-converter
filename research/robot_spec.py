"""Read the actual compiled Menagerie link and collider data; keep the same data for USD."""

import numpy as np
import mujoco as mj
from research.mj_walk import robot_model
from grec.scene import write_json
from grec.go2 import ROOT


def describe():
    m = robot_model()
    links = []
    for i in range(1, m.nbody):
        b = m.body(i)
        assert np.allclose(b.quat, [1.0, 0.0, 0.0, 0.0])
        parent = int(b.parentid[0])
        l = dict(
            name=b.name,
            parent=m.body(parent).name if parent else None,
            pos=b.pos,
            mass=float(b.mass[0]),
            com=b.ipos,
            inertia=b.inertia,
            axes=b.iquat,
            geoms=[],
        )
        if parent:
            j = m.joint(int(b.jntadr[0]))
            assert np.allclose(j.pos, 0.0) and np.allclose(
                j.axis, np.eye(3)[np.argmax(j.axis)]
            )
            l["joint"] = dict(
                axis="XYZ"[np.argmax(j.axis)], name=j.name, limits=np.rad2deg(j.range)
            )
        for k in np.where(m.geom_bodyid == i)[0]:
            g = m.geom(int(k))
            if g.contype[0] == 0 and g.conaffinity[0] == 0:
                continue
            kind = {
                mj.mjtGeom.mjGEOM_BOX: "box",
                mj.mjtGeom.mjGEOM_CYLINDER: "cylinder",
                mj.mjtGeom.mjGEOM_SPHERE: "sphere",
            }[g.type[0]]
            l["geoms"].append(
                dict(name=g.name, kind=kind, pos=g.pos, rot=g.quat, size=g.size)
            )
        links.append(l)
    return links


if __name__ == "__main__":
    write_json(ROOT / "results/go2/links.json", describe())
