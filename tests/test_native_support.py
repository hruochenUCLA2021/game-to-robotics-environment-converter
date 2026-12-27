"""An untagged visual over a solid, plus a separate invisible wall. No object names are filtered."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from grec.__main__ import main
from grec.convert import convert, export
from grec.godot_query import GodotQuery
from grec.route import check_flat
from grec.scene import Snapshot
from grec.support import RouteUnavailable
from grec.verification import model_digests

ROOT = Path(__file__).resolve().parents[1]
SCENE = "res://native.tscn"
LINE = [-3.0, 0.0, 0.0, 0.0, 6.0]
WALL = [-3.0, 1.3, 0.0, 0.0, 6.0]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("native")
    for f in ("native.tscn", "project.godot"):
        shutil.copyfile(ROOT / "tests/fixture" / f, root / f)
    subprocess.run(
        [ROOT / "scripts/godot.sh", "--path", root, "--import"], timeout=60, check=True
    )
    return root


def run(monkeypatch, project, dest, *args):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grec",
            "--project",
            str(project),
            "--scene",
            SCENE,
            "--out",
            str(dest),
            *map(str, args),
        ],
    )
    main()
    return json.loads((dest / "run.json").read_text())


def test_static_visual_and_native_have_identical_solids(monkeypatch, project, tmp_path):
    plain, conservative, native = [
        tmp_path / name for name in ("plain", "visual", "native")
    ]
    a = run(monkeypatch, project, plain)
    b = run(monkeypatch, project, conservative, "--route", *LINE)
    c = run(monkeypatch, project, native, "--route", *LINE, "--route-source", "godot")
    assert a["route_status"] == "not_requested" and not (plain / "reference").exists()
    assert b["route_status"] == "rejected" and not (conservative / "reference").exists()
    assert c["route_status"] == "eligible" and c["status"] == "review"
    assert (
        model_digests(plain / "model")
        == model_digests(native / "model")
        == model_digests(conservative / "model")
    )
    result = json.loads((native / "model/route_check.json").read_text())
    assert result["route_source"] == "godot" and result["godot"]["off_3cm"] == 0
    assert (
        not result["visual_support_ok"]
        and result["visual_mismatch_sources"]["Paint"] > 0
    )
    assert not result["trigger_hits"]
    assert result["source_comparison"]["floor_sources"] == {"Pad/Collider": result["n"]}
    assert not result["source_comparison"]["horizontal_hits"]
    sample = np.load(native / "model/samples.npz")
    assert not sample["godot_overhead"].any() and np.max(abs(sample["godot"])) < 0.001
    assert sample["visual"].max() > 0.4 and not sample["trigger_mask"].any()


@pytest.mark.parametrize(
    "line,reason",
    [(WALL, "godot_body_obstructed"), ([3.0, 0.0, 0.0, 0.0, 5.0], "godot_missing")],
)
def test_native_does_not_approve_a_wall_or_void(
    monkeypatch, project, tmp_path, line, reason
):
    result = run(
        monkeypatch, project, tmp_path, "--route", *line, "--route-source", "godot"
    )
    assert result["route_status"] == "rejected"
    assert not (tmp_path / "model/route.json").exists()
    assert (
        reason
        in json.loads((tmp_path / "model/route_check.json").read_text())["reasons"]
    )


def test_source_detects_a_wall_missing_from_mjcf(monkeypatch, project, tmp_path):
    run(monkeypatch, project, tmp_path / "initial")
    snap = Snapshot(tmp_path / "initial/source")
    geoms, report = convert(snap)
    export(
        [g for g in geoms if g["path"] == "Pad/Collider"], tmp_path / "partial", report
    )
    assert check_flat(snap, tmp_path / "partial", WALL)["eligible"]
    ref = GodotQuery(project, SCENE, tmp_path / "query", 1, 0)
    result = check_flat(snap, tmp_path / "partial", WALL, reference=ref)
    assert result["blocked"] == 0
    assert not result["eligible"] and "godot_body_obstructed" in result["reasons"]
    assert result["source_comparison"]["obstruction_sources"]["Wall/Collider"] >= 13
    assert not (tmp_path / "partial/route.json").exists()


def test_native_route_goes_through_original_character(monkeypatch, project, tmp_path):
    result = run(
        monkeypatch,
        project,
        tmp_path,
        "--spawn-route",
        "Pilot",
        "--route-source",
        "godot",
    )
    assert result["route_status"] == "eligible"
    a = json.loads((tmp_path / "proposal/anchor.json").read_text())
    x, y, z, yaw, length = a["candidate"]
    assert 0 <= a["anchor_distance_m"] <= length
    assert (
        np.linalg.norm(
            np.array([x, y])
            + a["anchor_distance_m"]
            * np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))])
        )
        < 1e-6
    )
    assert abs(z) < 1e-6 and a["root_collider"] == "Pad/Collider"
    assert len(list((tmp_path / "reference").glob("*/hits.json"))) == 3


def test_reference_failure_preserves_model(monkeypatch, project, tmp_path):
    def unavailable(*a, **kw):
        raise RouteUnavailable("missing scene reference")

    monkeypatch.setattr(GodotQuery, "query", unavailable)
    info = run(
        monkeypatch, project, tmp_path, "--route", *LINE, "--route-source", "godot"
    )
    assert info["route_status"] == "unavailable" and info["export_status"] == "verified"
    assert not (tmp_path / "model/route.json").exists()


def test_reference_requires_trusted_project(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grec",
            "--snapshot",
            "abc",
            "--route-source",
            "godot",
            "--suggest-route",
            "--out",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit):
        main()
