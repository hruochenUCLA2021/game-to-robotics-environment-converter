"""Regression cases for support, occlusion, stance and provenance."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from grec import passage

ROOT = Path(passage.__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "length, count", [(0.01, 2), (0.125, 2), (2.0, 17), (9.12, 74), (38.8, 312)]
)
def test_stations(length, count):
    q = passage.question([2.0, 1.0, 3.0, 90.0, length], "res://ledge.tscn", 1)
    assert len(q["stations"]) == count
    np.testing.assert_allclose(
        q["stations"][-1], [2.0, 1.0 + length, 3.0, -1.0, 0.0], atol=1.0e-10
    )
    assert q["distances_m"][-1] == length
    assert all(0 < s <= 0.125 for s in np.diff(q["distances_m"]))


@pytest.mark.parametrize(
    "route",
    [[0, 0, 0, 0, -2], [1, 1, 1], [2, 1, 0, 0, 201], [0, 0, 0, 0, 0], [0, 0, 0, np.nan, 2]],
)
def test_bad_routes(route):
    with pytest.raises(ValueError):
        passage.question(route, "res://map.tscn", 1)


def test_missing_or_nonfinite_height():
    assert passage.states([[False, "", 0.035, None, 0]], 1) == [(False, False)]
    assert passage.states([[True, "w", 0.035, -0.035, 0]], 1) == [(True, True)]
    for v in (
        [False, "", 0, 0],
        [True, 1, 0, 0, 0],
        [False, "", 0, 0, np.nan],
        [False, "", 0, True, 0],
    ):
        with pytest.raises(ValueError):
            passage.states([v], 1)
    with pytest.raises(ValueError):
        passage.states([], 1)


def test_solid_has_priority_and_station_count_is_paired():
    q = passage.question([0, 0, 0, 0, 0.125], "res://x", 1)

    def record(rows):
        return dict(rows=rows, version="test", physics="test")

    blocked = [True, "wall", 0.0, 0.0, 0.0]
    gap = [False, "", None, None, None]
    clear = [False, "", 0.0, 0.0, 0.0]
    report = passage.summarize(
        q,
        dict(
            godot=record([blocked, gap]),
            mujoco=record([gap, blocked]),
            isaac=record([clear, clear]),
        ),
    )
    assert report["engines"]["godot"]["label"] == "solid"
    assert report["engines"]["mujoco"]["station_changes"] == 2
    assert report["engines"]["isaac"]["station_changes"] == 2
    assert not report["labels_agree"]
    assert not report["all_open"]
    assert not report["station_bits_agree"]


def command(*cmd, expected=0):
    result = subprocess.run(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120
    )
    assert result.returncode == expected, result.stdout
    return result.stdout


def test_trusted_scene(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    for file in ("project.godot", "ledge.tscn"):
        shutil.copy(ROOT / "examples" / "ledge" / file, project)
    command(ROOT / "scripts/godot.sh", "--path", project, "--import")
    scene = ["--project", project, "--scene", "res://ledge.tscn"]
    dest = tmp_path / "export"
    command(
        sys.executable, "-m", "grec", *scene, "--preset", "go2", "--repair-static", "--out", dest
    )
    model = dest / "model"
    report = passage.read(model / "report.json")
    assert report["exported_nodes"] == 5 and report["skipped"]["Area3D"] == 1
    base = [*scene, "--model", model]
    cases = [
        ("center", [0.02, 0, 0, 0, 5], "open"),
        ("post", [0.02, 1, 0, 0, 5], "solid"),
        ("end", [5, 0, 0, 0, 2.5], "solid"),
        ("gap", [1, 0, 0, 180, 2], "unsupported"),
    ]
    for label, line, want in cases:
        folder = tmp_path / label
        argv = SimpleNamespace(
            project=project,
            scene=scene[-1],
            model=model,
            route=line,
            out=folder,
            isaac_python=None,
        )
        doc = passage.audit(argv)
        assert doc["labels_agree"]
        assert doc["engines"]["godot"]["label"] == want
        assert doc["all_open"] == (want == "open")
        assert passage.read(folder / "passage.json") == doc
        assert set(doc["engines"]) == {"godot", "mujoco"}
        if label == "end":
            for record in doc["engines"].values():
                assert "Bridge/Limit" in record["first_blocker_counts"]
    command(
        sys.executable,
        "-m",
        "grec.passage",
        *base,
        "--route",
        "5",
        "0",
        "0",
        "0",
        "2.5",
        "--out",
        tmp_path / "reject",
        "--require-open",
        expected=2,
    )
    stance_result = tmp_path / "stance"
    command(
        sys.executable,
        "-m",
        "grec.stance",
        *base,
        "--route",
        ".02",
        "0",
        "0",
        "0",
        "5",
        "--out",
        stance_result,
    )
    rec = json.loads((stance_result / "stance.json").read_text())
    assert rec["original_supported"] is False and rec["first_valid_shift_m"] == 0.375
    np.testing.assert_allclose(rec["proposed"], [0.395, 0.0, 0.0, 0.0, 4.625])
    with pytest.raises(FileExistsError):
        passage.audit(argv)
    with pytest.raises(ValueError, match="within"):
        passage.static_input(project, "res://../project/ledge.tscn", model, line)
    with (model / "scene.xml").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="changed"):
        passage.static_input(project, scene[-1], model, line)


def test_native_stance_ray_excludes_unfrozen_lift(tmp_path):
    """An animated floor must not support a static-only route by accident."""
    from grec.godot_query import GodotQuery

    project = tmp_path / "elevator"
    project.mkdir()
    shutil.copy(ROOT / "examples/ledge/project.godot", project)
    (project / "ledge.tscn").write_text(
        "[gd_scene load_steps=2 format=3]\n"
        '[sub_resource type="BoxShape3D" id="Floor"]\n'
        "size = Vector3(2, 0.2, 2)\n"
        '[node name="Stage" type="Node3D"]\n'
        '[node name="Lift" type="AnimatableBody3D" parent="."]\n'
        '[node name="Pad" type="CollisionShape3D" parent="Lift"]\n'
        "position = Vector3(0,-0.1,0)\n"
        'shape = SubResource("Floor")\n'
    )
    command(ROOT / "scripts/godot.sh", "--path", project, "--import")
    rays = np.array([[[0.0, 0.0, 0.18], [0.0, 0.0, -0.18]]])
    found = {}
    for mode in (None, "rigid", "animatable", "both"):
        query = GodotQuery(
            project, "res://ledge.tscn", tmp_path / str(mode), 1, 0, freeze_bodies=mode
        )
        dist, _, _ = query.query(rays, "lift")
        found[mode] = bool(dist[0] >= 0)
    assert found == {None: False, "rigid": False, "animatable": True, "both": True}
