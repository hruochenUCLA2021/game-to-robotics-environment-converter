"""Boundary policy regression tests, including a native Godot scene with shared shapes."""

import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from grec import passage
from grec.audit import audit
from grec.convert import convert
from grec.verification import verified_input
from grec.walls import select, solid_interiors

ROOT = Path(passage.__file__).resolve().parents[1]


def snapshot(
    kind="WorldBoundaryShape3D",
    *,
    normal=(1.0, 0.0, 0.0),
    size=(0.1, 2, 5),
    rotation=0,
    tag=False,
    visible=None,
    **kwargs,
):
    transform = Rotation.from_euler("z", rotation, degrees=True).as_matrix().T.tolist() + [
        [0, 0, 0]
    ]
    c = dict(
        path="Root/Shape",
        transform=transform,
        body="StaticBody3D",
        kind=kind,
        disabled=False,
        mask=1,
        layer=1,
    )
    if kind == "WorldBoundaryShape3D":
        c.update(normal=list(normal), distance=0)
    elif kind == "BoxShape3D":
        c.update(size=list(size))
    c.update(kwargs)
    node = dict(
        type="CollisionShape3D", path=c["path"], groups=["grec_invisible_wall"] if tag else []
    )
    v = [dict(path=visible, visible=True)] if visible else []
    return SimpleNamespace(
        doc=dict(
            source="res://test.tscn",
            engine="test",
            nodes=[node],
            colliders=[c],
            visuals=v,
            warnings=[],
        )
    )


@pytest.mark.parametrize(
    "normal,rotation,ignore",
    [
        ((1, 0, 0), 0, True),
        ((0, 0, -1), 0, True),
        ((0, 1, 0), 90, True),
        ((1, 0, 0), 90, False),
        ((0, 1, 0), 0, False),
        ((0, -1, 0), 0, False),
        ((0, 1, 1), 0, False),
        ((1, 0.001, 0), 0, False),
    ],
)
def test_world_orientation_and_default_preservation(normal, rotation, ignore):
    snap = snapshot(normal=normal, rotation=rotation)
    original = deepcopy(snap.doc)
    kept, _ = convert(snap)
    groups, rep = convert(snap, invisible_walls="ignore")
    assert len(kept) == 1 and len(groups) == int(not ignore)
    assert rep["skipped"].get("ignored_wall", 0) == int(ignore)
    assert rep["issues"] == [] and snap.doc == original
    assert rep["collision_decisions"][0]["status"] == ("ignored_wall" if ignore else "exported")


@pytest.mark.parametrize(
    "item",
    [
        dict(visible="Root/Panel/Mesh"),
        dict(visible="Root"),
        dict(visible="."),
        dict(layer=2),
        dict(disabled=True),
        dict(body="Area3D"),
        dict(body="RigidBody3D"),
        dict(original="GridMap"),
        dict(kind="BoxShape3D"),
        dict(kind="BoxShape3D", tag=True, size=(5, 0.1, 4)),
        dict(kind="BoxShape3D", tag=True, rotation=20),
        dict(kind="BoxShape3D", tag=True, size=(2, 2, 2)),
        dict(kind="SphereShape3D", tag=True),
    ],
)
def test_do_not_drop_unrelated_or_uncertain_objects(item):
    snap = snapshot(**item)
    view, info = select(snap, 1, "ignore")
    assert not info["ignored"] and view is snap


def test_tag_and_exact_path_are_specific_to_shape():
    snap = snapshot(kind="BoxShape3D", tag=True)
    original = deepcopy(snap.doc)
    other = dict(snap.doc["colliders"][0], path="Root/Second")
    snap.doc["colliders"].append(other)
    snap.doc["nodes"].append(dict(type="CollisionShape3D", path="Root/Second"))
    auto, rep = convert(snap, invisible_walls="ignore")
    assert [(g["id"], g["path"]) for g in auto] == [("g00001_000", "Root/Second")]
    assert rep["invisible_walls"]["ignored"][0]["kind"] == "BoxShape3D"
    specific, rep = convert(snap, ignore_walls=["Root/Second"])
    assert [(g["id"], g["path"]) for g in specific] == [("g00000_000", "Root/Shape")]
    assert snap.doc["colliders"][0] == original["colliders"][0]
    assert not other["disabled"]


def test_ignored_boundaries_do_not_select_an_empty_layer():
    from grec.repair import static_layer

    s = snapshot()
    floor = dict(s.doc["colliders"][0], path="Floor/Ground", layer=2, normal=[0, 1, 0])
    s.doc["colliders"].append(floor)
    s.doc["nodes"].append(dict(type="CollisionShape3D", path=floor["path"]))
    assert static_layer(s)["effective"] == 1
    assert static_layer(s, invisible_walls="ignore")["effective"] == 2
    assert static_layer(s, explicit=True, invisible_walls="ignore")["effective"] == 1


def test_invalid_boundary_is_reported_not_dropped_as_intentional():
    s = snapshot(normal=(0, 0, 0))
    gs, report = convert(s, invisible_walls="ignore")
    assert not gs and not report["invisible_walls"]["ignored"]
    assert report["issues"] == [["Root/Shape", "invalid world boundary"]]


def test_same_node_hidden_box_is_not_a_signal_to_drop_it():
    s = snapshot(kind="BoxShape3D")
    s.doc["nodes"][0].update(visible=False)
    s.doc["visuals"] = [dict(path="Root/Model", visible=False)]
    gs, report = convert(s, invisible_walls="ignore")
    assert len(gs) == 1 and not report["invisible_walls"]["ignored"]


@pytest.mark.parametrize(
    "item,paths",
    [
        ({}, ["Root"]),
        ({}, ["*"]),
        ({}, ["Root/Shape"] * 2),
        (dict(normal=(0, 1, 0)), ["Root/Shape"]),
        (dict(body="Area3D"), ["Root/Shape"]),
        (dict(layer=2), ["Root/Shape"]),
        (dict(disabled=True), ["Root/Shape"]),
        (dict(kind="BoxShape3D", size=(8, 0.1, 8)), ["Root/Shape"]),
    ],
)
def test_wrong_path_or_unsafe_override_fails(item, paths):
    with pytest.raises(ValueError):
        convert(snapshot(**item), ignore_walls=paths)


def test_avoid_closed_csg_interior_but_allow_passage_below_bridge():
    # One watertight, concave bridge. Separate boxes with coincident edges
    # would be non-manifold after welding the Godot triangle soup.
    outline = [
        (-2.5, 0),
        (-1.5, 0),
        (-1.5, 1.5),
        (1.5, 1.5),
        (1.5, 0),
        (2.5, 0),
        (2.5, 2),
        (-2.5, 2),
    ]
    faces = [(0, 1, 2), (0, 2, 7), (7, 2, 3), (7, 3, 6), (3, 4, 5), (3, 5, 6)]
    bridge = trimesh.creation.extrude_triangulation(outline, faces, height=3)
    assert bridge.is_volume
    v = bridge.apply_translation([0, 0, -1.5]).triangles[:, ::-1].reshape(-1, 3)
    s = snapshot(
        kind="ConcavePolygonShape3D", original="CSGShape3D", points=0, visible="Root/Shape"
    )
    s.read = lambda key: v
    g = [dict(path="Root/Shape", source="ConcavePolygonShape3D")]
    assert solid_interiors(s, g, np.array([[0, 0, 0.36], [0, 0, 2.36], [0, 0, 1.4]])) == {}
    assert solid_interiors(s, g, np.array([[0, 0, 1.75], [2, 0, 1]])) == {"Root/Shape": 2}
    g[0]["approximation"] = "hollow_csg"
    assert solid_interiors(s, g, np.array([[2, 0, 1]])) == {}


def run(*args, expected=0):
    ret = subprocess.run(
        args, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=150
    )
    assert ret.returncode == expected, ret.stdout
    return ret.stdout


def test_shared_resources_and_native_policy(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    for f in ("project.godot", "ledge.tscn", "yard.tscn"):
        shutil.copy(ROOT / "examples/ledge" / f, project)
    raw = project / "yard.tscn"
    before = raw.read_bytes()
    run(ROOT / "scripts/godot.sh", "--path", project, "--import")
    src = ["--project", project, "--scene", "res://yard.tscn"]
    main = [sys.executable, "-m", "grec"]
    line = ["--route", "0", "0", "0", "0", "6"]
    base = [*main, *src, "--preset", "go2", "--repair-static", *line]
    for label, flags, num, passed in [
        ("keep", ["--invisible-walls", "keep"], 0, False),
        ("default", [], 3, True),
        ("partial", ["--ignore-wall", "Limits/East"], 1, False),
        ("pair", ["--ignore-wall", "Limits/East", "--ignore-wall", "Panels/GameLimit"], 2, True),
    ]:
        target = tmp_path / label
        run(*base, *flags, "--out", target)
        model = target / "model"
        record = passage.read(target / "run.json")
        assert record["export_status"] == "verified" and record["route_eligible"] == passed
        assert record.get("godot_errors") == 0 and len(record["ignored_walls"]) == num
        report = passage.read(model / "report.json")
        assert report["skipped"]["Area3D"] == 1 and report["exported_nodes"] == 6 - num
        assert len(report["invisible_walls"]["ignored"]) == num
        assert report["issues"] == []
        assert audit(model)["serialization_ok"]
        active = {g["path"] for g in passage.read(model / "shapes.json")}
        assert {"Panels/Ordinary", "Floor/Surface", "VisibleFence/Shape"} <= active
        if label == "partial":
            assert "Limits/West" in active and "Limits/East" not in active
            assert "Panels/GameLimit" in active
    # Explicit snapshot replay works without importing the project or changing node IDs.
    replay = tmp_path / "replay"
    run(
        *main,
        "--snapshot",
        tmp_path / "default/source",
        "--invisible-walls",
        "ignore",
        "--out",
        replay,
    )
    for file in ("scene.xml", "shapes.json", "ignored_walls.json"):
        assert (replay / "model" / file).read_bytes() == (
            tmp_path / "default/model" / file
        ).read_bytes()
    model = tmp_path / "default/model"
    compare = [sys.executable, "-m", "grec.passage", *src, "--model", model]
    run(*compare, "--out", tmp_path / "src-test", "--require-open", expected=2)
    run(*compare, "--out", tmp_path / "chosen", "--require-selected-open")
    doc = passage.read(tmp_path / "chosen/passage.json")
    assert doc["engines"]["godot"]["label"] == "solid" and not doc["all_open"]
    assert doc["after_wall_filter"]["all_open"] and doc["after_wall_filter"]["station_bits_agree"]
    assert doc["engines"]["mujoco"]["unsupported"] == 0
    run(sys.executable, "-m", "grec.stance", *src, "--model", model, "--out", tmp_path / "stance")
    assert passage.read(tmp_path / "stance/stance.json")["wall_reference"] == "filtered_copy"
    assert before == raw.read_bytes()
    # Moving a named boundary in the input must invalidate the filtered native reference.
    raw.write_bytes(before.replace(b"Vector3(4, 0, 0)", b"Vector3(5, 0, 0)"))
    run(*compare, "--out", tmp_path / "stale", expected=1)
    assert "Selected wall changed" in (tmp_path / "stale/godot_filtered.log").read_text()
    assert not (tmp_path / "stale/passage.json").exists()
    # Losing or editing the sidecar must not silently revert to unfiltered queries.
    (model / "ignored_walls.json").write_text(json.dumps([]))
    with pytest.raises(ValueError, match="ignored_walls.json"):
        verified_input(model)
    assert not audit(model)["serialization_ok"]
    run(
        *main,
        *src,
        "--invisible-walls",
        "keep",
        "--ignore-wall",
        "Limits/East",
        "--out",
        tmp_path / "bad",
        expected=2,
    )
