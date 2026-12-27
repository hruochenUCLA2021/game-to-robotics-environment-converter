"""Real Godot shape queries and trace validation on an authored layer-zero sensor."""

import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from grec.areas import area_index
from grec.scene import Snapshot, write_json
from grec.tasks import body_hits, body_score
from research.area_check import describe, godot_poses, query, robot_shapes, sensors

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "tests/fixture"


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    d = tmp_path_factory.mktemp("area")
    subprocess.run(
        [ROOT / "scripts/snapshot.sh", PROJECT, "res://visual_only.tscn", d],
        timeout=45,
        check=True,
    )
    return Snapshot(d)


def test_layer_and_source_filters(snap):
    areas = area_index(snap)
    assert areas["areas"][0]["shapes"][0]["layer"] == 0
    with pytest.raises(ValueError, match="monitor"):
        sensors(snap, areas, ["Collect"], 2)
    with pytest.raises(ValueError, match="distinct"):
        sensors(snap, areas, ["Collect", "Collect"], 1)
    with pytest.raises(ValueError, match="inactive"):
        sensors(snap, areas, ["Other"], 1)
    areas["areas"][0]["shapes"][0]["mask"] = 2
    with pytest.raises(ValueError, match="differs"):
        sensors(snap, areas, ["Collect"], 1)


@pytest.mark.parametrize(
    "shape",
    [
        'type="sphere" size=".05"',
        'type="box" size=".05 .02 .03"',
        'type="cylinder" size=".05 .03"',
    ],
)
def test_native_parts_enter_before_point_and_reset(snap, tmp_path, shape):
    areas = area_index(snap)
    entries = sensors(snap, areas, ["Collect"], 1)
    body = f'<mujoco><worldbody><body name="root"><freejoint/><geom pos=".2 0 0" {shape}/></body></worldbody></mujoco>'
    m = mj.MjModel.from_xml_string(body)
    sim = SimpleNamespace(m=m, d=mj.MjData(m), qid=np.empty(0, int))
    parts = robot_shapes(m)
    assert len(parts) == 1
    frames = np.zeros((5, 8))
    frames[:, 0] = np.arange(5) / 50
    frames[:, 1] = [-1.0, -0.4, -0.1, 0.4, 1.0]
    frames[:, 3] = 0.4
    frames[:, 4] = 1.0
    packed = godot_poses(sim, parts, frames)
    raw = query(PROJECT, tmp_path, "res://visual_only.tscn", entries, parts, packed)
    assert raw[:, 0].tolist() == [0, 2, 3, 0, 0]
    report = describe(raw[:, 0], frames[:, 1:4], areas, "Collect", 1, parts)
    assert report["disagreements"] == 0
    assert report["godot_robot"]["events"][0]["sample"] == 1
    assert report["godot_point"]["events"][0]["sample"] == 2
    assert report["godot_robot"]["events"][1]["event"] == "exit"
    # A reset with an initial overlap cannot earn a later entry reward.
    early = describe(
        np.array([2, 0, 2, 0, 0]), frames[:, 1:4], areas, "Collect", 1, parts
    )
    assert body_score(early["godot_robot"]["events"], 1.0)["total_reward"] == 0.0


def test_body_report_rejects_changed_trace_or_events(tmp_path):
    trial = tmp_path / "trial_00.csv"
    trial.write_text("t\n0\n.02\n")
    write_json(tmp_path / "summary.json", dict(backend="sample"))
    report = tmp_path / "check"
    parts = [dict(geom=23)]
    frame = dict(
        samples=2,
        trial=0,
        trace_sha256=hashlib.sha256(trial.read_bytes()).hexdigest(),
        areas={
            "Goal": dict(
                godot_robot=dict(
                    inside_samples=1,
                    events=[dict(sample=1, time_s=0.02, event="enter", geoms=[23])],
                )
            )
        },
    )
    write_json(
        report / "summary.json",
        dict(
            schema="grec.area_check/1",
            backend="sample",
            control_hz=50,
            robot=parts,
            areas_sha256="a",
            model_sha256="b",
            robot_layer=1,
            trials=[frame],
        ),
    )
    write_json(
        report / trial.stem / "queries.json",
        dict(areas=[dict(path="Goal")], robot=parts, samples=2),
    )
    raw = report / trial.stem / "hits.json"
    write_json(raw, [[0], [2]])
    task = dict(areas_sha256="a", robot_layer=1, target="Goal", avoid=[])
    record = dict(model_sha256="b", requested_trials=1)
    events = body_hits(report, trial, task, record)["Goal"]
    assert body_score(events, 1.0)["total_reward"] == 1.0
    write_json(raw, [[0], [0]])
    with pytest.raises(ValueError, match="raw overlap"):
        body_hits(report, trial, task, record)
    trial.write_text("t\n0\n.04\n")
    with pytest.raises(ValueError, match="trajectory"):
        body_hits(report, trial, task, record)


def test_hollow_sensor_checks_native_triangles_without_inventing_an_interior(tmp_path):
    src = tmp_path / "src"
    subprocess.run(
        [ROOT / "scripts/snapshot.sh", PROJECT, "res://sensor_face.tscn", src],
        check=True,
        timeout=45,
    )
    sensor = Snapshot(src)
    areas = area_index(sensor)
    entries = sensors(sensor, areas, ["Panel"], 4)
    shape = entries[0]["shapes"][0]
    assert shape["points_sha256"] and shape["backface_collision"]
    parts = [dict(geom=2, kind="sphere", size=[0.05, 0.0, 0.0])]
    # Query both sides of the original translated triangular patch.
    x = np.array([0.0, 0.72, 0.78, 1.4])
    points = np.column_stack([x, np.full(4, 0.4), np.full(4, 0.25)])
    packed = np.column_stack(
        [points, np.tile(np.eye(3).ravel(), (4, 1)), points]
    ).astype("<f4")
    hits = query(
        PROJECT, tmp_path / "actual", "res://sensor_face.tscn", entries, parts, packed
    )[:, 0]
    assert hits.tolist() == [0, 2, 2, 0]
    case = describe(hits, points, areas, "Panel", 4, parts)
    assert case["point_check"] == "unavailable"
    assert case["godot_robot"]["inside_samples"] == 2
    shape["points_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Native area query"):
        query(
            PROJECT,
            tmp_path / "stale",
            "res://sensor_face.tscn",
            entries,
            parts,
            packed,
        )


@pytest.mark.parametrize("kind", ["sphere", "box", "cylinder", "capsule"])
def test_standalone_keeps_separate_point_and_shape_flags(kind):
    from grec.events import PointTask
    from grec.sensing import BodySensor

    volume = dict(
        kind=kind,
        pos=[0.0, 0.0, 0.0],
        quat=[1.0, 0.0, 0.0, 0.0],
        radius=0.25,
        height=0.5,
        size=[0.5, 0.5, 0.5],
    )
    area = dict(
        path="Goal",
        monitoring=True,
        shapes=[dict(path="Goal/S", mask=1, disabled=False, volume=volume)],
    )
    task = PointTask(dict(schema="grec.areas/1", areas=[area]), "Goal")
    parts = [
        dict(kind=t, size=[0.04, 0.04, 0.04]) for t in ("box", "cylinder", "sphere")
    ]
    sensor = BodySensor(parts, [task])
    rotations = np.repeat(np.eye(3)[None], 3, axis=0)
    x = np.array([0.26, 0.0, 0.0])
    assert sensor.measure(x, np.tile(x, (3, 1)), rotations) == [14]
    assert sensor.measure(np.zeros(3), np.tile(x, (3, 1)), rotations) == [15]
    assert sensor.measure(x, np.tile(x + 0.2, (3, 1)), rotations) == [0]
    assert sensor.d.time == 0 and sensor.d.ncon == 0 and sensor.m.nq == 0


def test_small_box_gap_and_rotated_contacts():
    from scipy.spatial.transform import Rotation

    from grec.sensing import boxes_overlap

    rot = Rotation.from_euler("xyz", [0.81, -0.42, 0.91]).as_matrix()
    a = np.zeros(3)
    sa = np.array([0.1065, 0.01225, 0.017])
    sb = np.array([0.625, 0.625, 0.9])
    for gap, contact in [
        (0.000746287, False),
        (0.000001, False),
        (0.0, True),
        (-0.001, True),
    ]:
        b = rot[:, 1] * (sa[1] + sb[1] + gap)
        assert boxes_overlap(a, rot, sa, b, rot, sb) == contact
        assert boxes_overlap(b, rot, sb, a, rot, sa) == contact


def test_standalone_matches_native_fixture_shapes(snap, tmp_path):
    from grec.events import PointTask
    from grec.sensing import BodySensor

    areas = area_index(snap)
    entries = sensors(snap, areas, ["Collect"], 1)
    m = mj.MjModel.from_xml_string("""<mujoco><worldbody><body name="base"><freejoint/>
      <geom type="box" pos=".20 .03 0" size=".11 .03 .04"/>
      <geom type="cylinder" pos="0 .16 0" size=".03 .1"/>
      <geom type="sphere" pos="-.15 -.02 .1" size=".06"/>
    </body></worldbody></mujoco>""")
    sim = SimpleNamespace(m=m, d=mj.MjData(m), qid=np.empty(0, int))
    parts = robot_shapes(m)
    frames = np.zeros((87, 8))
    frames[:, 0] = np.arange(len(frames)) / 50
    frames[:, 1] = np.linspace(-0.8, 0.8, len(frames))
    frames[:, 3] = 0.4
    frames[:, 4:8] = np.array([0.91, 0.12, 0.22, -0.31]) / np.linalg.norm(
        [0.91, 0.12, 0.22, -0.31]
    )
    native = query(
        PROJECT,
        tmp_path,
        "res://visual_only.tscn",
        entries,
        parts,
        godot_poses(sim, parts, frames),
    )
    probe = BodySensor(parts, [PointTask(areas, "Collect")])
    local = []
    for frame in frames:
        sim.d.qpos[:7] = frame[1:]
        mj.mj_forward(m, sim.d)
        original = sim.d.geom_xpos.copy()
        local.append(probe.measure(frame[1:4], sim.d.geom_xpos, sim.d.geom_xmat))
        np.testing.assert_array_equal(original, sim.d.geom_xpos)
    np.testing.assert_array_equal(native, local)
