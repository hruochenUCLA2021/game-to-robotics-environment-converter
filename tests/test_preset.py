"""Static game-map preset, opt-in mesh inference and source correspondence."""

import copy
import json
import sys
from pathlib import Path

import pytest

from grec.__main__ import main
from grec.audit import audit
from grec.events import PointTask
from grec.merge import merge_model
from grec.mesh_collision import add_mesh_collisions
from grec.scene import Snapshot
from grec.verification import verified_input

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixture"


def read(p):
    return json.loads(p.read_text())


def cli(monkeypatch, d, *flags, scene="visual_only"):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grec",
            "--project",
            str(FIXTURE),
            "--scene",
            f"res://{scene}.tscn",
            "--out",
            str(d),
            *flags,
        ],
    )
    main()
    return d / "model"


def test_candidates_require_explicit_selection(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="mesh_candidates"):
        cli(monkeypatch, tmp_path, "--preset", "go2")
    d = tmp_path / "model"
    assert not (d / "scene.xml").exists()
    assert read(tmp_path / "run.json")["selectable_meshes"] == 1
    choices = read(d / "mesh_candidates.json")
    assert [k for k, v in choices.items() if v["allowed"]] == ["Level"]
    assert "Area3D" in choices["Collect/Marker"]["reason"]
    assert "CharacterBody3D" in choices["Player/Skin"]["reason"]
    s = Snapshot(tmp_path / "source")
    before = copy.deepcopy(s.doc)
    original = s.buf
    for bad in [
        ["Collect/Marker"],
        ["Player/Skin"],
        ["Hidden"],
        ["Unknown"],
        ["Level", "Level"],
    ]:
        with pytest.raises(ValueError):
            add_mesh_collisions(s, bad, 1)
    with pytest.raises(ValueError, match="single collision layer"):
        add_mesh_collisions(s, ["Level"], 3)
    enhanced, records = add_mesh_collisions(s, ["Level"], 1)
    assert records[0]["index"] == 1 and len(enhanced.buf) > len(s.buf)
    assert s.doc == before and s.buf == original


def test_inferred_only_level_and_original_trigger(monkeypatch, tmp_path):
    d = cli(
        monkeypatch,
        tmp_path,
        "--collision-mesh",
        "Level",
        "--preset",
        "go2",
        "--static-visuals",
        "--route",
        "-3",
        "0",
        "0",
        "0",
        "6",
    )
    assert verified_input(d, require_route=True, require_visuals=True)
    r = read(d / "report.json")
    assert r["authored_shapes"] == 1 and r["inferred_collision"][0]["triangles"] == 2
    assert r["skipped"] == {"Area3D": 1}
    assert r["auto_support"]["applied"] == 1
    assert {g["path"] for g in read(d / "shapes.json")} == {"Level"}
    assert read(d / "usd_meshes.json")[0]["inferred_from"] == "Level"
    check = read(d / "route_check.json")
    assert (
        check["eligible"] and check["route_source"] == "visual" and not check["blocked"]
    )
    assert check["trigger_hits"]["Collect/Marker"] > 0
    regions = read(d / "areas.json")
    assert regions["areas"][0]["role"] == "trigger_only"
    task = PointTask(regions, "Collect")
    assert task.step([0, 0.03, 0.4])["inside"]
    assert not (d / "reward.json").exists()
    assert len(read(tmp_path / "source/scene.json")["colliders"]) == 1


def test_preset_and_source_override(monkeypatch, tmp_path):
    a = cli(monkeypatch, tmp_path / "default", "--preset", "go2", scene="booleans")
    b = cli(
        monkeypatch,
        tmp_path / "source",
        "--usd-mesh",
        "source",
        "--support-depth-mm",
        "12",
        "--preset",
        "go2",
        scene="booleans",
    )
    info = read(a.parent / "run.json")
    assert info["route_status"] == "not_requested" and not (a / "route.json").exists()
    assert info["options"]["mode"] == "surface" and info["options"]["bake_csg"]
    assert info["options"]["support_depth_mm"] == "local"
    assert info["options"]["route_source"] == "visual"
    assert (b / "scene.xml").read_bytes() == (a / "scene.xml").read_bytes()
    assert read(b / "report.json")["support_depth_mm"] == 12
    assert read(b / "report.json")["usd_mesh"] == "source"
    rep = read(a / "report.json")
    assert rep["usd_mesh"] == "auto" and rep["usd_source"]["box_sources"]
    merge_model(a, tmp_path / "merged")
    assert verified_input(tmp_path / "merged")
    assert audit(tmp_path / "merged")["serialization_ok"]
    rep["usd_source"]["box_sources"].pop()
    (a / "report.json").write_text(json.dumps(rep))
    assert not audit(a)["serialization_ok"]


@pytest.mark.parametrize(
    "flags",
    [
        ["--collision-mesh", "Level"],
        [
            "--preset",
            "go2",
            "--collision-mesh",
            "Level",
            "--route-source",
            "godot",
            "--suggest-route",
        ],
        ["--mode", "surface", "--support-depth-mm", "auto"],
        ["--match-jolt-scales", "--frames", "1"],
    ],
)
def test_unsafe_combinations_are_explicit(monkeypatch, tmp_path, flags):
    with pytest.raises(SystemExit):
        cli(monkeypatch, tmp_path, *flags)
    assert not (tmp_path / "run.json").exists()
