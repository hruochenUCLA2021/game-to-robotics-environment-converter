"""Task selection changes route eligibility only. No dynamic game assets required."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grec.__main__ import main
from grec.area_route import AreaRoute, check_reset, interval, touches
from grec.events import PointTask, compile_volume
from grec.scene import write_json
from grec.support import RouteUnavailable, select_route
from grec.tasks import collection, evaluate
from grec.verification import verified_input

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixture"


def read(p):
    return json.loads(p.read_text())


def cli(monkeypatch, d, *flags):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grec",
            "--project",
            str(FIXTURE),
            "--scene",
            "res://visual_only.tscn",
            "--preset",
            "go2",
            "--collision-mesh",
            "Level",
            "--out",
            str(d),
            *flags,
        ],
    )
    main()
    return d / "model"


@pytest.mark.parametrize("kind", ["box", "sphere", "capsule", "cylinder"])
def test_many_points_match_scalar_membership(kind):
    v = dict(
        kind=kind,
        radius=0.3,
        height=0.8,
        size=[0.5, 0.7, 0.9],
        pos=[1.0, 0.5, 2.0],
        quat=np.roll(Rotation.from_euler("xyz", [0.1, -0.2, 0.3]).as_quat(), 1),
    )
    query = compile_volume(v)
    points = np.random.default_rng(7).normal(size=(3, 41, 3)) * 0.4 + v["pos"]
    expected = np.array([query(x) for x in points.reshape(-1, 3)]).reshape(3, 41)
    assert query(np.array(v["pos"])) is True
    np.testing.assert_array_equal(query(points), expected)


def test_swept_box_check_and_height_filter(tmp_path):
    assert interval([0, 0], [1, 0], [0.5, 0], [0.6, 1]) == pytest.approx((0.5, 0.6))
    assert interval([0, 2], [1, 2], [0.5, 0], [0.6, 1]) is None
    assert interval([1, 1], [0, 0], [0.5, 0], [0.6, 1]) == pytest.approx((0.4, 0.5))
    volume = dict(
        kind="box", pos=[0.1, 0.29, 0.3], size=[0.01, 0.01, 0.2], quat=[1, 0, 0, 0]
    )
    shape = dict(mask=4, disabled=False, path="Laser/Shape", volume=volume)
    area = dict(path="Laser", monitoring=True, shapes=[shape])
    f = tmp_path / "areas.json"
    write_json(f, dict(schema="grec.areas/1", areas=[area]))
    with pytest.raises(ValueError, match="monitor"):
        AreaRoute(f, avoid=["Laser"])
    with pytest.raises(ValueError, match="distinct"):
        AreaRoute(f, "Laser", ["Laser"], 4)
    task = AreaRoute(f, avoid=["Laser"], robot_layer=4)
    # Only the two endpoints are sampled. The segment still passes the laser.
    report, fail = task.check([-2.0, 0, 0, 0, 4], [0, 4])
    assert fail == ["excluded_area_overlap"]
    assert report["excluded_intervals_m"]["Laser"][0] == pytest.approx([1.795, 2.405])
    assert not task.check([-2.0, 0, 1, 0, 4], [0, 4])[1]
    assert not task.check([-2.0, -0.3, 0, 0, 4], [0, 4])[1]


@pytest.mark.parametrize("kind", ["box", "sphere", "cylinder", "capsule"])
def test_start_band_checks_whole_rotated_volume(kind):
    center = np.array([1.6, -0.22, 3.0])
    rotation = Rotation.from_euler("xyz", [-0.3, 0.48, 1.2])
    v = dict(
        pos=center,
        quat=np.roll(rotation.as_quat(), 1),
        kind=kind,
        radius=0.02,
        height=0.02,
        size=[0.04, 0.04, 0.02],
    )
    x, y, z = rotation.as_matrix().T
    assert touches(v, center - x, center + x)
    assert touches(v, center, center)
    assert not touches(v, center - x + 0.05 * y, center + x + 0.05 * y)
    assert not touches(v, center - x + 0.05 * z, center + x + 0.05 * z)
    assert touches(v, center - 0.1 * z, center + 0.1 * z)
    if kind == "capsule":
        assert touches(v, center + 0.021 * z, center + 0.04 * z)


def test_start_band_rejects_a_nominal_outside_start(tmp_path):
    v = dict(
        kind="sphere", radius=0.11, pos=[0.05, 0.11, 0.34], quat=[1.0, 0.0, 0.0, 0.0]
    )
    a = dict(
        path="Range",
        monitoring=True,
        shapes=[dict(path="Range/S", mask=1, disabled=False, volume=v)],
    )
    f = tmp_path / "areas.json"
    write_json(f, dict(schema="grec.areas/1", areas=[a]))
    rule = AreaRoute(f, "Range")
    assert not rule.start_clear(0.0, 0.0, 0.0, 0.0)
    assert rule.start_clear(-0.2, 0.0, 0.0, 0.0)
    assert rule.start_clear(-0.2, 0.0, 0.0, 90.0)
    report, reasons = rule.check([0.0, 0.0, 0.0, 0.0, 4.0], np.arange(0, 4.01, 0.025))
    assert not report["goal"]["initial"]
    assert "target_overlaps_start_band" in reasons


def test_reverse_direction_to_begin_outside_the_target():
    x, y = np.meshgrid(np.arange(81) * 0.1, np.arange(25) * 0.1)
    valid = np.ones(x.shape, dtype=bool)
    target = (x < 1.5) & (abs(y - 1.2) < 0.4)
    line, _ = select_route(valid, x, y, 0.1, target=target)
    assert line[0] > 6 and line[2] == 180 and line[3] >= 3
    with pytest.raises(RouteUnavailable):
        select_route(valid, x, y, 0.1, target=valid)


@pytest.mark.parametrize("angle", [45, 135, 225, 315])
def test_diagonal_only_after_both_axial_starts_are_blocked(angle):
    x, y = np.meshgrid(np.arange(65) * 0.1, np.arange(65) * 0.1)
    free = np.ones(x.shape, dtype=bool)
    target = np.hypot(x - 3.2, y - 3.2) < 1.0
    axial, _ = select_route(free, x, y, 0.1, target=target)
    assert axial[2] in (0, 90)
    line, _ = select_route(
        free, x, y, 0.1, target=target, start_clear=lambda a, b, yaw: yaw == angle
    )
    assert line[2] == angle and line[3] > 7
    unit = [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))]
    assert np.array(line[:2]) + np.array(unit) * line[3] / 2 == pytest.approx(
        [3.2, 3.2], abs=1.0e-3
    )


@pytest.mark.parametrize("kind", ["sphere", "box", "cylinder", "capsule"])
def test_go2_reset_guard_includes_front_colliders(tmp_path, kind):
    v = dict(
        kind=kind,
        radius=0.10,
        size=[0.2] * 3,
        height=0.2,
        pos=[0.51, 0.0, 0.34],
        quat=[1.0, 0.0, 0.0, 0.0],
    )
    area = dict(
        path="Goal",
        monitoring=True,
        shapes=[dict(mask=1, disabled=False, path="Goal/Shape", volume=v)],
    )
    f = tmp_path / "areas.json"
    write_json(f, dict(schema="grec.areas/1", areas=[area]))
    point = AreaRoute(f, "Goal")
    robot = AreaRoute(f, "Goal", go2_start=True)
    assert point.start_clear(0, 0, 0, 0)
    assert not robot.start_clear(0, 0, 0, 0)
    assert robot.start_clear(-0.2, 0, 0, 0)
    # The near face is 461 mm from the base. The legacy 460 mm release
    # would accept it even though the default posture now reaches 462 mm.
    v["pos"][0] = 0.561
    write_json(f, dict(schema="grec.areas/1", areas=[area]))
    prior = AreaRoute(f, "Goal", go2_start=True)
    prior.start_radius = 0.46
    assert prior.start_clear(0, 0, 0, 0)
    receipt = dict(
        target="Goal",
        robot_layer=1,
        areas_sha256=prior.sha,
        goal=dict(start_radius_m=0.46),
    )
    with pytest.raises(ValueError, match="reset envelope"):
        check_reset(tmp_path, receipt, [0, 0, 0, 0, 5])
    assert check_reset(tmp_path, receipt, [-0.2, 0, 0, 0, 5]) == 0.47
    receipt["goal"]["start_radius_m"] = 0
    assert check_reset(tmp_path, receipt, [0, 0, 0, 0, 5]) is None


def test_selected_target_and_avoidance_leave_all_colliders_untouched(
    monkeypatch, tmp_path
):
    line = ["--route", "-3", "0", "0", "0", "6"]
    a = cli(monkeypatch, tmp_path / "free", *line)
    b = cli(monkeypatch, tmp_path / "excluded", *line, "--avoid-area", "Collect")
    c = cli(
        monkeypatch,
        tmp_path / "goal",
        *line,
        "--target-area",
        "Collect",
        "--static-visuals",
    )
    for name in (
        "scene.xml",
        "scene.usdc",
        "shapes.json",
        "usd_meshes.json",
        "areas.json",
    ):
        assert (
            (a / name).read_bytes()
            == (b / name).read_bytes()
            == (c / name).read_bytes()
        )
    assert read(a / "route_check.json")["eligible"]
    assert "area_task" not in read(a / "route_check.json")
    assert not (b / "route.json").exists()
    assert read(b / "route_check.json")["reasons"] == ["excluded_area_overlap"]
    assert verified_input(c, require_route=True, require_visuals=True)
    t = read(c / "route_check.json")["area_task"]
    assert t["target"] == "Collect" and t["goal"]["samples"] > 0
    assert read(c / "route_check.json")["thin_supports"] == []
    assert t["goal"]["start_radius_m"] == 0.47
    assert sum(read(c / "route_check.json")["mjcf_support_ids"].values()) == 3133
    # A changed area file invalidates the route, even with identical physics.
    with (c / "areas.json").open("a") as out:
        out.write(" ")
    with pytest.raises(ValueError, match="Area definitions changed"):
        verified_input(c, require_route=True)


def test_suggestions_use_selected_static_regions(monkeypatch, tmp_path):
    a = cli(
        monkeypatch, tmp_path / "goal", "--suggest-route", "--target-area", "Collect"
    )
    b = cli(
        monkeypatch, tmp_path / "avoid", "--suggest-route", "--avoid-area", "Collect"
    )
    for m in (a, b):
        r = read(m / "route_check.json")
        assert r["eligible"] and not r["area_task"]["excluded_intervals_m"]
    assert read(a / "route_check.json")["area_task"]["goal"]["samples"] > 0
    assert read(a / "route.json") != read(b / "route.json")


def test_reward_is_optional_and_isolated_art_uses_measured_entry(monkeypatch, tmp_path):
    model = cli(
        monkeypatch,
        tmp_path / "scene",
        "--route",
        "-3",
        "0",
        "0",
        "0",
        "6",
        "--target-area",
        "Collect",
        "--visuals",
    )
    receipt = read(model / "route_check.json")
    t = tmp_path / "trials"
    write_json(
        t / "input.json",
        dict(
            model_sha256=receipt["model_sha256"],
            area_task=receipt["area_task"],
            requested_trials=1,
        ),
    )
    summary = dict(
        control_hz=50,
        backend="synthetic",
        route_params=receipt["route"],
        trials=[dict(trial=0, status="reached", seed=1, elapsed_s=0.08)],
    )
    write_json(t / "summary.json", summary)
    trace = t / "trial_00.csv"
    trace.write_text(
        "t,x,y,z,along\n0,-3,0,.34,0\n.02,0,0,.34,3\n.04,.6,0,.34,3.6\n.06,0,0,.32,3\n.08,3,0,.32,6\n"
    )
    assert evaluate(model, t)["total_reward"] == 0.0
    scored = evaluate(model, t, reward=1.25)
    assert scored["passed"] == 1 and scored["total_reward"] == 1.25
    assert [e["event"] for e in scored["trials"][0]["target_events"]] == [
        "enter",
        "exit",
        "enter",
        "exit",
    ]
    pick = collection(model, trace)
    assert pick["sample"] == 1 and pick["time_s"] == 0.02 and len(pick["groups"]) == 1
    task = PointTask(read(model / "areas.json"), "Collect", first_entry_reward=1.25)
    assert task.step([0, 0, 0.32])["reward"] == 0.0
    task.reset()
    task.step([1.0, 0, 0.32])
    assert task.step([0, 0, 0.32])["reward"] == 1.25
    original = trace.read_text()
    trace.write_text(original.replace("0,-3,0,.34,0", "0,0,0,.34,3"))
    bad = evaluate(model, t, reward=1.25)
    assert bad["passed"] == 0 and bad["total_reward"] == 0
    assert bad["trials"][0]["target_entered"]
    assert not bad["trials"][0]["target_started_outside"]
    assert collection(model, trace)["sample"] is None
    trace.write_text(original.replace(".04,.6,0,.34,3.6", ".04,.6,0,.34,8"))
    with pytest.raises(ValueError, match="distances"):
        evaluate(model, t)
    trace.write_text(original.replace(".04,.6,", ".05,.6,"))
    with pytest.raises(ValueError, match="mistimed"):
        evaluate(model, t)
    receipt["area_task"]["target"] = "Other"
    write_json(
        t / "input.json",
        dict(
            model_sha256=receipt["model_sha256"],
            area_task=receipt["area_task"],
            requested_trials=1,
        ),
    )
    with pytest.raises(ValueError, match="different task"):
        evaluate(model, t)


@pytest.mark.parametrize(
    "flags",
    [
        ["--avoid-area", "Collect"],
        ["--robot-layer", "2", "--suggest-route"],
        ["--target-area", "Collect", "--robot-layer", "0", "--suggest-route"],
    ],
)
def test_invalid_options(monkeypatch, tmp_path, flags):
    with pytest.raises(SystemExit):
        cli(monkeypatch, tmp_path, *flags)
    assert not (tmp_path / "run.json").exists()
