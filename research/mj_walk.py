"""MuJoCo trials. Robot articulation from MuJoCo Menagerie, selectable pinned locomotion policies."""

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from grec.go2 import torque, NAMES, DT, ROOT
from grec.locomotion import DEFAULT_POLICY, create_policy


def robot_model(world=None, step=DT, stock=False, *, sky=False):
    src = ROOT / "references/repos/mujoco_menagerie/unitree_go2"
    xml = ET.parse(src / "go2.xml").getroot()
    xml.find("compiler").set("meshdir", str(src / "assets"))
    xml.find("option").set("timestep", str(step))
    if not stock:
        j = xml.find(".//default[@class='go2']/joint")
        j.set("damping", "0")
        j.set("frictionloss", "0")
        j.set("armature", "0.003")
    # Exclude robot-robot contacts, as in the training configuration.
    for g in xml.findall(".//worldbody//geom"):
        if g.get("class") != "visual":
            g.set("contype", "2")
            g.set("conaffinity", "1")
    if world:
        env = ET.parse(world).getroot()
        if env.find("asset") is not None:
            for asset in env.find("asset"):
                if asset.get("file"):
                    asset.set(
                        "file", str((Path(world).parent / asset.get("file")).resolve())
                    )
                xml.find("asset").append(asset)
        xml.find("worldbody").extend(env.find("worldbody"))
    else:
        ET.SubElement(
            xml.find("worldbody"),
            "geom",
            name="ground",
            type="plane",
            size="0 0 .1",
            friction=".8 .005 .0001",
        )
    if sky and xml.find(".//texture[@type='skybox']") is None:
        ET.SubElement(
            xml.find("asset"),
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1="0.26 0.51 0.76",
            rgb2="0.88 0.91 0.92",
            width="512",
            height="3072",
        )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class MJRunner:
    def __init__(self, m, policy_name=DEFAULT_POLICY):
        self.policy_name = policy_name
        self.m = m
        self.d = mj.MjData(m)
        self.jid = np.array([m.joint(n).id for n in NAMES])
        self.act = np.array([m.actuator(n[:-6]).id for n in NAMES])
        self.qid = m.jnt_qposadr[self.jid]
        self.vid = m.jnt_dofadr[self.jid]
        self.step_count = round(0.02 / m.opt.timestep)
        self.monitor = None

    def reset(self, p, yaw):
        d = self.d
        m = self.m
        mj.mj_resetData(m, d)
        d.qpos[:3] = p
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.policy = create_policy(self.policy_name)
        d.qpos[self.qid] = self.policy.q
        mj.mj_forward(m, d)

    def state(self):
        d = self.d
        return (
            d.qpos[:3].copy(),
            d.qpos[3:7].copy(),
            d.qvel[:3].copy(),
            d.qvel[3:6].copy(),
            d.qpos[self.qid],
            d.qvel[self.vid],
        )

    def contacts(self):
        result = np.zeros(4)
        feet = {
            self.m.geom(leg).id: i for i, leg in enumerate(["FL", "FR", "RL", "RR"])
        }
        force = np.zeros(6)
        for j, c in enumerate(self.d.contact):
            for geom in c.geom:
                if geom in feet:
                    mj.mj_contactForce(self.m, self.d, j, force)
                    result[feet[geom]] += force[0]
        return result

    def step(self, cmd):
        d = self.d
        m = self.m
        p, r, v, w, q, dq = self.state()
        R = Rotation.from_quat(np.roll(r, -1)).as_matrix()
        target = self.policy.update(R.T @ v, w, -R[2], cmd, q, dq)
        for _ in range(self.step_count):
            d.ctrl[self.act] = torque(
                target, d.qpos[self.qid], d.qvel[self.vid], *self.policy.gains
            )
            mj.mj_step(m, d)
            if self.monitor is not None:
                self.monitor.record()
        return p, r, v, w, q, dq


if __name__ == "__main__":
    for stock in [True, False]:
        for dt in [0.005, 0.002]:
            sim = MJRunner(robot_model(step=dt, stock=stock))
            sim.reset([0, 0, 0.4], 0.0)
            for i in range(300):
                p, r, *_ = sim.step([0.65 if i >= 30 else 0.0, 0.0, 0.0])
                if i % 50 == 49 or p[2] < 0.14:
                    print(stock, dt, i, p.round(3), r.round(3))
                if p[2] < 0.14:
                    break
