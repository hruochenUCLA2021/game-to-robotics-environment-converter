"""Large-scene search limits are independent of exported map extent and replay."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from grec import support
from grec.convert import box
from grec.scene import write_json
from research import render_walk


def test_budgeted_search_preserves_explicit_bounds(monkeypatch):
    actor = dict(
        type="CharacterBody3D",
        path="Agent",
        transform=[[1, 0, 0], [0, 1, 0], [0, 0, 1], [30, 1, -40]],
    )
    snap = SimpleNamespace(doc=dict(nodes=[actor]))
    shapes = [dict(box([0, 0, -1], [200, 200, 2]), id="all")]
    seen = []

    def propose(snapshot, bounds, roi, step):
        seen.append(bounds)
        if bounds is None or max(bounds) > 100:
            raise support.LargeRegion("large")
        yield [0, 0, 0, 0, 5], dict(selection="mock")

    monkeypatch.setattr(support, "_propose", propose)
    trials = []
    choices = list(support.suggestion_candidates(snap, shapes=shapes, windows=trials))
    assert seen[0] is None and 1 <= len(trials) <= 4
    assert len(trials) == len(choices) and trials[0]["seed"] == "actor Agent"
    assert trials[0]["proposed"] == 1 and choices[0][1]["window_seed"] == "actor Agent"
    lo, hi = np.reshape(trials[0]["xy_bounds"], (2, 2))
    assert np.all(lo < [30, 40]) and np.all(hi > [30, 40])
    count = sum(
        np.prod(np.ceil(np.diff(np.reshape(w["xy_bounds"], (2, 2)), axis=0) / 0.04))
        for w in trials
    )
    assert count <= support.MAX_CELLS
    with pytest.raises(support.LargeRegion):
        list(support.suggestion_candidates(snap, [-200, -200, 200, 200], shapes=shapes))


def test_scene_window_clips_roi_and_skips_external_actors():
    snap = SimpleNamespace(doc=dict(nodes=[]))
    shapes = [dict(box([0, 0, -0.1], [200, 300, 0.2]), id="pad")]
    roi = np.array([[1.0, 2.0, -1.0], [15.0, 5.0, 1.0]])
    options = list(support.local_windows(snap, shapes, roi, 0.04))
    assert len(options) == 1 and options[0][0] == pytest.approx([1, 2, 15, 5])
    assert options[0][1] == "collision_bounds"
    assert not list(support.local_windows(snap, shapes, roi + 400.0, 0.04))


def test_fallback_can_find_real_surface_without_changing_geometry(
    monkeypatch, tmp_path
):
    import subprocess
    from pathlib import Path

    from grec.scene import Snapshot

    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            root / "scripts/snapshot.sh",
            root / "tests/fixture",
            "res://moving.tscn",
            tmp_path / "source",
        ],
        check=True,
        timeout=45,
    )
    snap = Snapshot(tmp_path / "source")
    next(n for n in snap.doc["visuals"] if n["path"] == "Crate/Art")["transform"][3][
        0
    ] = 95
    monkeypatch.setattr(support, "MAX_CELLS", 25000)
    windows = []
    shapes = [dict(box([-6.0, 0.0, -0.2], [4.0, 2.0, 0.4]), id="deck")]
    # Include a distant visual instance but restrict automatic searches
    # to the supported collision footprint.
    candidates = list(
        support.suggestion_candidates(snap, shapes=shapes, windows=windows)
    )
    assert windows and windows[0]["seed"] == "collision_bounds"
    assert candidates and -8 <= candidates[0][0][0] <= -4
    assert len(snap.doc["colliders"]) == 6


def test_smooth_camera_does_not_edit_or_retime_poses():
    rows = np.zeros((501, 20))
    rows[:, 0] = np.arange(len(rows)) * 0.02
    rows[:, 1] = np.linspace(-6.0, 6.0, len(rows))
    rows[:, 3] = np.sin(rows[:, 0] * 37) * 0.1
    orig = rows.copy()
    path, azimuth, distance = render_walk.camera_path(
        rows, 135.0, 1.68, 0.06, 0.05, 70.0, 1.38
    )
    assert [azimuth[0], azimuth[-1]] == pytest.approx([135, 205])
    assert [distance[0], distance[-1]] == pytest.approx([1.68, 1.38])
    assert np.all(np.diff(azimuth) > 0) and np.all(np.diff(distance) < 0)
    assert np.std(path[:, 2]) < np.std(rows[:, 3]) * 0.25
    np.testing.assert_array_equal(rows, orig)


def test_replay_validates_headers_route_and_timestamps(tmp_path, monkeypatch):
    path = tmp_path / "trial_00.csv"
    monkeypatch.setattr(
        render_walk, "verified_input", lambda *a, **k: {"scene.xml": "abc"}
    )
    route = [1.0, 2.0, 0.0, 0.0, 4.0]
    write_json(tmp_path / "route.json", route)
    write_json(
        tmp_path / "summary.json",
        dict(route_params=route, control_hz=50, trials=[dict(trial=0, elapsed_s=0.04)]),
    )
    header = "t,x,y,z,qw,qx,qy,qz," + ",".join("j" + str(k) for k in range(12))
    rows = np.zeros((3, 20))
    rows[:, 0] = [0.0, 0.02, 0.04]
    rows[:, 4] = 1.0
    np.savetxt(path, rows, header=header, delimiter=",", comments="")
    assert render_walk.trace_for(tmp_path, path)[1].shape == (3, 20)
    write_json(tmp_path / "input.json", dict(model_sha256={"scene.xml": "changed"}))
    with pytest.raises(ValueError, match="different collision"):
        render_walk.trace_for(tmp_path, path)
    write_json(tmp_path / "input.json", dict(model_sha256={"scene.xml": "abc"}))
    rows[1, 0] = 0.03
    np.savetxt(path, rows, header=header, delimiter=",", comments="")
    with pytest.raises(ValueError, match="pose"):
        render_walk.trace_for(tmp_path, path)
    write_json(tmp_path / "route.json", [1.0, 2.0, 0.0, 0.0, 5.0])
    with pytest.raises(ValueError, match="route"):
        render_walk.trace_for(tmp_path, path)
    path.write_text(json.dumps({"untouched": True}))
    with pytest.raises(FileExistsError):
        render_walk.write_media(path, iter(()), 640, 360, 25)
    assert json.loads(path.read_text()) == {"untouched": True}


def test_hidden_deck_requires_native_reference_for_automatic_route(
    monkeypatch, tmp_path
):
    import sys
    from pathlib import Path

    from grec.__main__ import main
    from grec.verification import verified_input

    project = Path(__file__).resolve().parents[1] / "tests/fixture"
    digests = []
    for mode in ("visual", "godot"):
        d = tmp_path / mode
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "grec",
                "--project",
                str(project),
                "--scene",
                "res://collision_only.tscn",
                "--out",
                str(d),
                "--suggest-route",
                "--route-source",
                mode,
            ],
        )
        main()
        digests.append(verified_input(d / "model", require_route=mode == "godot"))
        info = json.loads((d / "run.json").read_text())
        assert info["model_shapes"] == 2 and info["area_count"] == 1
        if mode == "visual":
            assert (
                info["route_status"] == "unavailable"
                and not (d / "model/route.json").exists()
            )
            continue
        assert info["route_status"] == "eligible"
        proposal = json.loads((d / "proposal/report.json").read_text())
        assert proposal["attempts"][0]["selection"] == "collision_rays"
        result = json.loads((d / "model/route_check.json").read_text())
        assert result["support_visual"]["missing"] == result["n"]
        assert result["source_comparison"]["floor_sources"] == {
            "Slab/Solid": result["n"]
        }
        x, y, z, yaw, length = result["route"]
        assert (
            z == 2
            and yaw == 0
            and length >= 3
            and x + length < 1
            and x < -2 < x + length
        )
    assert digests[0] == digests[1]
