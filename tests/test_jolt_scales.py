"""Independent checks of explicit static Jolt scale matching and native reports."""

import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from grec.__main__ import main
from grec.anchor import collision_heights
from grec.convert import convert
from grec.godot_query import GodotQuery
from grec.jolt import match_scales, validate_scale_messages
from grec.support import RouteUnavailable


def source(kind="CapsuleShape3D", scale=(1.0, 0.7, 1.0)):
    axes = np.diag(scale)
    center = np.array([1.0, 5.0, -1.0])
    body = dict(
        path="Pillar", type="StaticBody3D", transform=[*axes.tolist(), center.tolist()]
    )
    shape = dict(
        path="Pillar/Shape",
        kind=kind,
        radius=0.4,
        height=2.0,
        layer=1,
        mask=1,
        disabled=False,
        body="StaticBody3D",
        transform=[
            *axes.tolist(),
            (center + axes @ np.array([0.2, 1.0, 0.3])).tolist(),
        ],
    )
    return SimpleNamespace(
        doc=dict(
            source="res://test.tscn",
            engine="4.7",
            physics_engine="Jolt Physics",
            frames=0,
            colliders=[shape],
            nodes=[body],
            visuals=[],
            warnings=[],
        )
    )


@pytest.mark.parametrize(
    "kind,scale,actual",
    [
        ("CylinderShape3D", (1.0, 1.2, 1.2), (1.1, 1.2, 1.1)),
        ("SphereShape3D", (1.0, 0.7, 1.0), (0.9, 0.9, 0.9)),
        ("CapsuleShape3D", (1.0, 0.7, 1.0), (0.9, 0.9, 0.9)),
    ],
)
def test_body_and_local_offset_are_adjusted_without_overwriting_input(
    kind, scale, actual
):
    s = source(kind, scale)
    original = copy.deepcopy(s.doc)
    view, ledger = match_scales(s)
    assert s.doc == original and len(ledger) == 1
    assert ledger[0]["effective_scale"] == pytest.approx(actual)
    center = np.array([1.0, 5.0, -1.0]) + np.array(actual) * [0.2, 1.0, 0.3]
    assert ledger[0]["effective_origin"] == pytest.approx(center)
    before, rep = convert(s)
    assert rep["issues"] and not before
    after, rep = convert(view)
    assert not rep["issues"] and len(after) == 1
    assert after[0]["radius"] == pytest.approx(0.4 * actual[0])


def test_different_engine_and_ambiguous_shape_hierarchy_are_left_alone():
    s = source()
    s.doc["physics_engine"] = "GodotPhysics3D"
    with pytest.raises(ValueError, match="Jolt Physics"):
        match_scales(s)
    s = source()
    s.doc["colliders"][0]["transform"][0][0] *= 1.4
    assert not match_scales(s)[1]
    s = source()
    s.doc["colliders"].append(dict(s.doc["colliders"][0], path="Pillar/Other"))
    assert not match_scales(s)[1]


def test_accept_only_exact_multiset():
    s = source()
    _, ledger = match_scales(s)
    line = (
        "ERROR: Failed to correctly scale body 'Pillar:<StaticBody3D#14863>'. "
        "A scale of (1.000000, 0.700000, 1.000000) is not supported by Jolt Physics for this shape/body. "
        "The scale will instead be treated as (0.900000, 0.900000, 0.900000)."
    )
    assert validate_scale_messages([line], ledger) == 1
    for bad in (
        [],
        ["ERROR: Parse issue"],
        [line, line],
        [line.replace("Pillar", "Other")],
        [line.replace("0.900000", "0.960000")],
        [line.replace("1.000000", "1.1")],
    ):
        with pytest.raises(ValueError):
            validate_scale_messages(bad, ledger)


def test_native_jolt_scaled_capsule_and_cylinder(tmp_path, monkeypatch):
    # Include an offset to distinguish applying a scale to the body vs only to the shape.
    p = tmp_path / "source"
    p.mkdir()
    (p / ".godot").mkdir()
    (p / "project.godot").write_text(
        'config_version=5\n[physics]\n3d/physics_engine="Jolt Physics"\n'
    )
    (p / "scaled.tscn").write_text("""[gd_scene format=3]
[sub_resource type="CylinderShape3D" id="Post"]
height = 4.0
radius = 0.8
[sub_resource type="CapsuleShape3D" id="Cap"]
height = 2.0
radius = 0.4
[node name="Fixture" type="Node3D"]
[node name="Pillar" type="StaticBody3D" parent="."]
transform = Transform3D(1.4,0,0,0,3.4,0,0,0,1,0,0,0)
[node name="Shape" type="CollisionShape3D" parent="Pillar"]
position = Vector3(0, 2, 0)
shape = SubResource("Post")
[node name="Candle" type="StaticBody3D" parent="."]
transform = Transform3D(1,0,0,0,0.7,0,0,0,1,4,0,0)
[node name="Shape" type="CollisionShape3D" parent="Candle"]
position = Vector3(0.1, 1, 0)
shape = SubResource("Cap")
""")
    d = tmp_path / "d"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grec",
            "--project",
            str(p),
            "--scene",
            "res://scaled.tscn",
            "--match-jolt-scales",
            "--out",
            str(d),
        ],
    )
    main()
    rep = json.loads((d / "model/report.json").read_text())
    assert not rep["issues"] and len(rep["jolt_scale_adjustments"]) == 2
    points = np.array([[0, 0, 16.0], [4.09, 0, 3.0]])
    rays = np.stack([points, points - [0.0, 0.0, 20.0]], axis=1)
    ref = GodotQuery(
        p,
        "res://scaled.tscn",
        tmp_path / "check",
        1,
        0,
        scale_adjustments=rep["jolt_scale_adjustments"],
    )
    dist, rows, _ = ref.query(rays, "source")
    assert np.all(dist > 0)
    assert points[:, 2] - dist == pytest.approx([13.6, 1.8], abs=1e-4)
    assert collision_heights(d / "model", points) == pytest.approx(
        points[:, 2] - dist, abs=1e-4
    )
    unverified = GodotQuery(p, "res://scaled.tscn", tmp_path / "plain", 1, 0)
    with pytest.raises(RouteUnavailable):
        unverified.query(rays, "invalid")
