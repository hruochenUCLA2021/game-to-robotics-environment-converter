"""Validation uses procedural solids independent of the game maps."""

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from shapely import Polygon, constrained_delaunay_triangles

from grec.audit import audit
from grec.clearance import envelope
from grec.convert import convert, export
from grec.layered import decompose
from grec.scene import C


def shape_of(points, holes=None):
    polygon = Polygon(points, holes)
    tri = np.array(
        [
            np.asarray(p.exterior.coords)[:3]
            for p in constrained_delaunay_triangles(polygon).geoms
        ]
    )
    xy, index = np.unique(tri.reshape(-1, 2), return_inverse=True, axis=0)
    return trimesh.creation.extrude_triangulation(xy, index.reshape(-1, 3), 1.0)


def snapshot(mesh, rot=np.eye(3), reflect=1):
    # Compose a Godot basis whose image in the converter is the requested rotation.
    basis = C.T @ rot @ np.diag([reflect, 1.0, 1.0]) @ C
    data = mesh.triangles.reshape(-1, 3) @ C
    shape = dict(
        path="Stage/Shape",
        body="StaticBody3D",
        layer=1,
        disabled=False,
        transform=[*basis.T.tolist(), [0.0, 0.0, 0.0]],
        kind="ConcavePolygonShape3D",
        points=[0, 0],
    )
    return SimpleNamespace(
        doc=dict(
            colliders=[shape],
            source="res://solid.tscn",
            engine="4.7",
            visuals=[],
            warnings=[],
        ),
        read=lambda ref: data.copy(),
    )


def volume(parts):
    return sum(ConvexHull(g["vertices"]).volume for g in parts)


def ring():
    return shape_of(
        [(-3, -2), (3, -2), (3, 2), (-3, 2)], [[(-2, 0), (0, -1), (2, 0), (0, 1)]]
    )


def test_ring_keeps_open_shaft_and_reloads(tmp_path):
    surface = ring()
    parts, report = convert(snapshot(surface), mode="layered")
    assert 1 < len(parts) <= 8 and not report["mesh_warnings"]
    assert report["approximations"] == {"layered_convex": len(parts)}
    assert volume(parts) == pytest.approx(20.0)
    assert envelope(np.array([-2.5, 0.0, 2.5]), np.zeros(3), np.zeros(3), parts)[
        0
    ].tolist() == [True, False, True]
    export(parts, tmp_path, report)
    assert audit(tmp_path)["serialization_ok"]


@pytest.mark.parametrize("reflect", [1.0, -1.0])
def test_local_axes_rotation_and_reflection(reflect, tmp_path):
    prism = shape_of([(0, 0), (5, 0), (4, 1), (1, 1), (1, 4), (0, 5)])
    rotation = Rotation.from_euler("xyz", [0.32, -0.17, 0.45]).as_matrix()
    snap = snapshot(prism, rotation, reflect)
    pieces, report = convert(snap, mode="layered")
    assert 1 < len(pieces) <= 5 and not report["mesh_warnings"]
    assert volume(pieces) == pytest.approx(abs(prism.volume), rel=1e-6)
    export(pieces, tmp_path, report)
    assert audit(tmp_path)["serialization_ok"]


def test_bevelled_collar_ends_remain_whole():
    m = trimesh.creation.revolve(
        np.array(
            [
                [0.0, -1.0],
                [0.9, -1.0],
                [1.0, -0.9],
                [1.0, -0.5],
                [1.3, -0.5],
                [1.3, 0.5],
                [1.0, 0.5],
                [1.0, 0.9],
                [0.9, 1.0],
                [0.0, 1.0],
            ]
        ),
        sections=26,
    )
    parts, report = convert(snapshot(m), mode="layered")
    assert not report["issues"] and not report["mesh_warnings"]
    assert len(parts) == 3 and volume(parts) == pytest.approx(abs(m.volume), rel=1e-6)
    assert sum((g["vertices"][:, 2] + g["pos"][2]).max() > 0.99 for g in parts) == 1


def test_decline_nonmanifold_and_undecomposable_curved_shape():
    tube = ring()
    tube.update_faces(np.arange(len(tube.faces) - 1))
    with pytest.raises(ValueError, match="closed"):
        decompose(tube, (C, np.zeros(3)))
    # A torus has non-convex sloped horizontal bands. Do not fill its
    # hole without telling callers that a component hull was used.
    curved = trimesh.creation.torus(
        major_radius=2.0, minor_radius=0.5, major_sections=24, minor_sections=16
    )
    parts, report = convert(snapshot(curved), mode="layered")
    assert len(parts) == 1 and not report["issues"]
    warning = report["mesh_warnings"][0]
    assert warning["reason"] == "convex_fill" and warning["layered"]


def test_hollow_solid_repeated_exports_have_same_geometry():
    src = snapshot(ring())
    first, _ = convert(src, mode="layered")
    second, _ = convert(src, mode="layered")
    assert len(first) == len(second)
    for a, b in zip(first, second):
        for key in ["pos", "vertices", "faces"]:
            np.testing.assert_array_equal(a[key], b[key])


def test_default_decomposition_and_legacy_components_are_distinct():
    from grec.__main__ import parser

    assert parser().parse_args(["--snapshot", "a", "--out", "b"]).mode == "layered"
    src = snapshot(ring())
    new, _ = convert(src)
    old, info = convert(src, mode="components")
    assert len(new) > 1 and len(old) == 1
    assert info["mesh_warnings"][0]["reason"] == "convex_fill"
