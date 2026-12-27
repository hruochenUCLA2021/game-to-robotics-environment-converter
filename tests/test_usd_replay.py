"""Exercise the USD replay layer using a small synthetic articulated model."""

import hashlib
import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from grec.scene import write_json
from research import usd_replay
from research.render_usd import subframes_at


@pytest.mark.parametrize("fps", [10, 25, 50])
def test_visibility_switch_settles_at_first_displayed_key(fps):
    times = range(0, 25, 50 // fps)
    event = dict(sample=7)
    actual = [k for i, k in enumerate(times) if subframes_at(times, i, 3, event) > 3]
    assert actual == [next(t for t in times if t >= 7)]
    for i in range(len(times)):
        assert subframes_at(times, i, 21, event) == 21
        assert subframes_at(times, i, 3, None) == 3
        assert subframes_at(times, i, 3, dict(sample=None)) == 3
    assert subframes_at([8], 0, 4, event) == 4


@pytest.mark.parametrize("collect", [False, True])
def test_replay_is_relative_and_does_not_add_contacts(tmp_path, monkeypatch, collect):
    model = tmp_path / "model"
    model.mkdir()
    stage = Usd.Stage.CreateNew(str(model / "with_visuals.usda"))
    UsdGeom.Xform.Define(stage, "/World/Visuals")
    UsdGeom.Mesh.Define(stage, "/World/Visuals/goal")
    UsdGeom.Mesh.Define(stage, "/World/Visuals/wall")
    monkeypatch.setattr(
        "grec.tasks.collection", lambda *_: dict(sample=2, groups=[dict(name="goal")])
    )
    floor = UsdGeom.Cube.Define(stage, "/World/Static/Ground")
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    stage.GetRootLayer().Save()
    del stage
    write_json(model / "audit.json", dict(usd=1))
    # All source poses are expressed in world coordinates. The second
    # visual has a nontrivial offset and rotates with a measured hinge.
    body = """<mujoco>
    <asset><mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
    <material name="paint" rgba=".1 .5 .2 1"/></asset>
    <worldbody><body name="base"><freejoint/>
    <geom type="mesh" mesh="tet" material="paint" group="2"/>
    <body name="link" pos="1 0 0">
    <joint type="hinge" axis="0 0 1"/>
    <geom type="mesh" mesh="tet" pos=".25 0 0" group="2"/>
    </body></body></worldbody>
    </mujoco>"""
    source = mj.MjModel.from_xml_string(body)
    monkeypatch.setattr(usd_replay, "robot_model", lambda: source)
    monkeypatch.setattr(
        usd_replay,
        "MJRunner",
        lambda m: SimpleNamespace(m=m, d=mj.MjData(m), qid=np.array([7])),
    )
    trial = tmp_path / "poses.csv"
    trial.write_text("fixture")
    write_json(tmp_path / "summary.json", dict(backend="synthetic"))
    poses = np.zeros((5, 9))
    poses[:, 0] = np.arange(5) / 50
    poses[:, 1] = np.arange(5) * 0.1
    poses[:, 4] = 1.0
    poses[:, 8] = np.arange(5) * 0.15
    monkeypatch.setattr(usd_replay, "trace_for", lambda *_: ([0, 0, 0, 0, 4], poses))
    dest = tmp_path / "output"
    usd_replay.export(
        model,
        trial,
        dest,
        azimuth=125,
        elevation=-18,
        distance=2.0,
        end_distance=1.5,
        orbit=25,
        lead=0.1,
        lift=0.1,
        fovy=50.0,
        collect_target=collect,
    )
    rep = json.loads((dest / "check.json").read_text())
    assert rep["checked_frames"] == [0, 2, 4] and rep["visual_meshes"] == 2
    assert rep["trial_sha256"] == hashlib.sha256(trial.read_bytes()).hexdigest()
    assert rep["position_max_m"] < 1e-8 and rep["rotation_element_max"] < 1e-8
    clip = Usd.Stage.Open(str(dest / "replay.usda"))
    assert clip.GetTimeCodesPerSecond() == 50 and clip.GetEndTimeCode() == 4
    assert list(clip.GetRootLayer().subLayerPaths) == [
        "./motion.usdc",
        "../model/with_visuals.usda",
    ]
    assert sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in clip.Traverse()) == 1
    goal = UsdGeom.Mesh.Get(clip, "/World/Visuals/goal").GetVisibilityAttr()
    assert goal.Get(1) == "inherited"
    assert goal.Get(2) == goal.Get(4) == ("invisible" if collect else "inherited")
    assert goal.GetTimeSamples() == ([0, 2] if collect else [])
    assert (
        not UsdGeom.Mesh.Get(clip, "/World/Visuals/wall")
        .GetVisibilityAttr()
        .GetTimeSamples()
    )
    view = clip.GetPrimAtPath(rep["camera"]).GetAttribute("xformOp:transform")
    assert view.GetNumTimeSamples() == 5 and view.Get(0) != view.Get(4)
    pos = clip.GetPrimAtPath("/World/Walk/Go2/base").GetAttribute("xformOp:translate")
    assert np.asarray(pos.Get(2)) == pytest.approx([0.2, 0.0, 0.0])
