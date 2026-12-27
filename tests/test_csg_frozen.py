"""Coverage for isolated native CSG, optional motion snapshots and trigger semantics."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from grec.__main__ import main
from grec.anchor import collision_heights
from grec.appearance import static_art
from grec.convert import convert
from grec.layered import section_prisms
from grec.scene import Snapshot
from grec.verification import verified_input

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "tests/fixture"


def read(p):
    return json.loads(p.read_text())


def cli(monkeypatch, scene, d, *flags):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grec",
            "--project",
            str(PROJECT),
            "--scene",
            "res://" + scene + ".tscn",
            "--out",
            str(d),
            *flags,
        ],
    )
    main()
    assert not read(d / "run.json")["godot_errors"]
    return d / "model"


def test_detached_boolean_operands_never_activate_game(monkeypatch, tmp_path):
    model = cli(
        monkeypatch,
        "booleans",
        tmp_path,
        "--bake-csg",
        "--usd-mesh",
        "source",
        "--static-visuals",
    )
    source = Snapshot(tmp_path / "source")
    assert source.doc["baked_csg"] and source.doc["frames"] == 0
    assert "gameplay tree" not in (tmp_path / "snapshot.log").read_text()
    assert len(source.doc["visuals"]) == 5
    assert {c["path"] for c in source.doc["colliders"]} == {
        "Gate",
        "Incline",
        "Column",
        "Block",
    }
    report = read(model / "report.json")
    assert not report["issues"] and report["usd_source"]["meshes"] == 4
    assert report["usd_source"]["single_closed_convex"] == 3
    patches = read(model / "usd_meshes.json")
    assert {m["path"]: len(m["usd_ids"]) for m in patches} == {
        "Gate": 4,
        "Incline": 1,
        "Column": 1,
        "Block": 1,
    }
    assert not report["mesh_warnings"] and report["mjcf_reloaded"] == 6
    assert verified_input(model, require_visuals=True)
    heights = collision_heights(
        model, np.array([[4.5, 1.0, 5.0], [8.0, 0.0, 5.0], [-5.0, 0.0, 5.0]])
    )
    assert heights == pytest.approx([1.0, 2.0, 1.0], abs=2e-5)
    from grec.source_mesh import surface_hits

    hits, _ = surface_hits(
        read(model / "usd_meshes.json"),
        [
            [[-1, 0, 1], [1, 0, 1]],
            [[-1, 1.5, 1], [1, 1.5, 1]],
            [[-1, 0, 2.4], [1, 0, 2.4]],
        ],
    )
    assert np.isinf(hits[0]) and hits[1:] == pytest.approx([0.9, 0.9], abs=1e-6)


def test_piecewise_sections_keep_negative_space_with_long_edges():
    # Extrude a nonconvex profile. Split an end far away so side triangles
    # span multiple intervals, without altering the constant outline.
    from scipy.spatial import ConvexHull
    from shapely import Polygon, constrained_delaunay_triangles

    outline = Polygon(
        [(0.0, 0.0), (3.0, 0.0), (3.0, 0.4), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]
    )
    sides = []
    for a, b in zip(outline.exterior.coords, list(outline.exterior.coords)[1:]):
        a0 = [*a, 0]
        a1 = [*a, 3]
        b0 = [*b, 0]
        b1 = [*b, 3]
        sides.extend([[a0, b0, b1], [a0, b1, a1]])
    # Add an internal cap plane to exercise all cuts without making that
    # artificial cap responsible for supporting any of the swept sides.
    for z in (0.0, 1.0, 3.0):
        for face in constrained_delaunay_triangles(outline).geoms:
            sides.append([[x, y, z] for x, y in list(face.exterior.coords)[:-1]])
    points = list(section_prisms(np.array(sides, float)))
    assert len(points) >= 4 and sum(
        ConvexHull(x).volume for x in points
    ) == pytest.approx(3 * outline.area)
    bad = np.array(sides, float)
    bad[0, 2, 1] += 0.2
    with pytest.raises(ValueError, match="parallel"):
        list(section_prisms(bad))


def test_unverified_csg_does_not_fill_holes():
    from grec.convert import csg_solids

    mesh = trimesh.creation.box()
    inside = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
    mixed = np.concatenate([mesh.triangles, inside.triangles[:, ::-1, :]])
    with pytest.raises(ValueError, match="nested"):
        csg_solids(mixed.reshape(-1, 3), (np.eye(3), np.zeros(3)))
    with pytest.raises(ValueError, match="open"):
        csg_solids(mesh.triangles[:-1].reshape(-1, 3), (np.eye(3), np.zeros(3)))


def test_plane_grid_preserves_original_topology_at_short_edges():
    from grec.orthogonal import boxes_from_planes

    # Subdivide the shared edge of a cube in both adjoining triangles.
    # Rounding the new vertex first collapses two triangles.
    cube = trimesh.creation.box(extents=[2.0, 4.0, 6.0])
    lo, hi = cube.edges_unique[0]
    v = cube.vertices
    point = v[lo] + (v[hi] - v[lo]) * 1e-7
    faces = []
    for f in cube.faces:
        if lo not in f or hi not in f:
            faces.append(v[f])
            continue
        for j in range(3):
            a, b, c = np.roll(f, -j)
            if {a, b} == {lo, hi}:
                faces.extend([[v[a], point, v[c]], [point, v[b], v[c]]])
                break
    raw = np.asarray(faces).reshape(-1, 3)
    parts = boxes_from_planes(raw)
    assert len(parts) == 1 and np.prod(parts[0]["size"]) == pytest.approx(48.0)
    with pytest.raises(ValueError, match="closed"):
        boxes_from_planes(raw[3:])
    # Unverified tilted or skewed surfaces may never get a box shortcut.
    tilt = np.eye(3)
    tilt[0, 1] = 0.03
    with pytest.raises(ValueError, match="orthogonal"):
        boxes_from_planes(raw @ tilt)


@pytest.fixture(scope="module")
def game(tmp_path_factory):
    out = tmp_path_factory.mktemp("motion")
    subprocess.run(
        [ROOT / "scripts/snapshot.sh", PROJECT, "res://moving.tscn", out],
        timeout=45,
        check=True,
    )
    return Snapshot(out)


@pytest.mark.parametrize(
    "option,expected",
    [
        (None, ["Deck"]),
        ("animatable", ["Deck", "Lift"]),
        ("rigid", ["Deck", "Crate"]),
        ("both", ["Deck", "Lift", "Crate"]),
    ],
)
def test_freeze_is_opt_in_and_excludes_triggers_and_player(game, option, expected):
    shapes, report = convert(game, freeze_bodies=option)
    assert [g["path"].split("/")[0] for g in shapes] == expected
    assert report["frozen_shapes"] == len(expected) - 1
    if "Crate" in expected:
        assert shapes[-1]["friction"] == pytest.approx(0.32)
    assert report["skipped"]["Area3D"] == 1 and report["skipped"]["disabled"] == 1
    assert report["skipped"]["CharacterBody3D"] == 1
    with pytest.raises(ValueError, match="Unknown frozen"):
        convert(game, freeze_bodies="Area3D")


def test_frozen_visuals_and_native_support(monkeypatch, tmp_path, game):
    filtered, omitted = static_art(game)
    assert len(game.doc["visuals"]) == 5 and len(omitted) == 3
    assert {item["path"] for item in filtered.doc["visuals"]} == {
        "Deck/Art",
        "Reward/Art",
    }
    model = cli(
        monkeypatch,
        "moving",
        tmp_path,
        "--freeze-bodies",
        "both",
        "--static-visuals",
        "--route-source",
        "godot",
        "--route",
        "4.5",
        "0",
        "0",
        "0",
        "3",
    )
    assert verified_input(model, require_visuals=True, require_route=True)
    assert [v["path"] for v in read(model / "appearance.json")["omitted_visuals"]] == [
        "Avatar/Art"
    ]
    assert read(model / "route_check.json")["source_comparison"]["floor_sources"] == {
        "Crate/Shape": 1573
    }
    assert read(tmp_path / "run.json")["frozen_shapes"] == 2
    assert read(tmp_path / "run.json")["area_count"] == 1
