"""Additional geometry and controller tests run on the current local implementation."""

import itertools
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
from grec import surfaces
from grec.audit import audit
from grec.boundary import normal, penetrates, plane
from grec.clearance import envelope
from grec.convert import bounds, box, convert, export
from grec.enclosure import box_skin, make_surface
from grec.repair import static_layer
from grec.scene import pose
from grec.stance import assess, requests
from scipy.spatial.transform import Rotation

IDENTITY = np.eye(3).tolist() + [[0.0, 0.0, 0.0]]


def layer(bits):
    return SimpleNamespace(
        doc=dict(colliders=[dict(layer=m, body="StaticBody3D", disabled=False) for m in bits])
    )


@pytest.mark.parametrize(
    "masks,want", [([2, 10], 2), ([16, 48, 80], 16), ([6, 10], 1), ([2, 8], 1), ([1, 2], 1), ([2, 4, 6], 1)]
)
def test_shared_layer(masks, want):
    assert static_layer(layer(masks))["effective"] == want
    assert static_layer(layer(masks), 1, explicit=True)["effective"] == 1


def test_halfspace_transform():
    c = dict(
        normal=[0.6, 0.8, 0],
        distance=3.0,
        transform=[[1.0, 0.2, 0], [0.0, 1.4, 0.4], [0.15, 0, 1.5], [1.0, 2.0, 3.0]],
    )
    g = plane(c)
    a, t = pose(c)
    for x, y in itertools.product([-10, 0, 15], repeat=2):
        p = a @ (3 * np.array(c["normal"]) + [0.8 * x, -0.6 * x, y]) + t
        assert abs((p - g["pos"]) @ normal(g)) < 1.0e-9
        assert penetrates(g, np.array([p - normal(g), p + normal(g)]), 0, 0).tolist() == [True, False]


def test_bad_plane():
    with pytest.raises(ValueError):
        plane(dict(normal=[0.0, 0.0, 0.0], distance=1, transform=IDENTITY))


def test_halfspace_in_both_files(tmp_path):
    c = dict(
        normal=[0.0, 1.0, 0.0],
        distance=0.0,
        transform=IDENTITY,
        kind="WorldBoundaryShape3D",
        body="StaticBody3D",
        path="boundary",
        mask=1,
        layer=1,
        disabled=False,
    )
    snap = SimpleNamespace(
        doc=dict(source="res://test.tscn", engine="test", colliders=[c], visuals=[], warnings=[])
    )
    gs, rep = convert(snap)
    assert len(gs) == 1 and gs[0]["kind"] == "plane"
    export(gs, tmp_path, rep)
    assert audit(tmp_path)["serialization_ok"]
    m = mj.MjModel.from_xml_path(str(tmp_path / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    ray = mj.mj_ray(m, d, np.array([150.0, -90.0, 1.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, None)
    assert ray == pytest.approx(1.0)
    hit, _ = envelope(np.array([0.0, 2.0]), np.array([0.0, 0.0]), np.array([-1.0, 0.0]), gs)
    assert hit.tolist() == [True, False]


@pytest.mark.parametrize("yaw", [0.0, 0.26, 1.7])
def test_shell_outer_extent_and_empty_interior(yaw):
    r = Rotation.from_euler("z", yaw).as_matrix()
    q = box([1.0, 2.0, 3.0], [2.0, 1.0, 4.0], r)
    skin = box_skin(q)
    assert len(skin) == 6
    assert np.isclose(sum(np.prod(c["size"]) for c in skin), 8 - np.prod(np.array(q["size"]) - 0.04))
    for c in skin:
        offset = abs((q["pos"] - c["pos"]) @ r)
        assert any(offset > c["size"] / 2)
        assert np.all(offset + c["size"] / 2 <= q["size"] / 2 + 1.0e-9)
    bb = np.array([bounds(c) for c in skin])
    np.testing.assert_allclose([bb[:, 0].min(0), bb[:, 1].max(0)], bounds(q), atol=1.0e-10)
    with pytest.raises(ValueError):
        box_skin(q, 0.6)


def test_opposed_and_repeated_faces():
    c = dict(kind="ConcavePolygonShape3D", backface_collision=False, points=0, transform=IDENTITY)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    src = SimpleNamespace(read=lambda k: np.vstack([pts, pts[::-1], pts, np.zeros((3, 3))]))
    gs, info = make_surface(c, src, None)
    assert info["two_sided_faces"] == 1 and info["collapsed_faces"] == 1 and info["duplicate_faces"] == 1
    assert len(gs) == 1 and gs[0]["approximation"] == "surface_prism_4mm"
    np.testing.assert_allclose(bounds(gs[0])[:, 2], [-0.002, 0.002])


def test_bad_merge_restores_both_faces(monkeypatch):
    import trimesh

    m = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]], process=False)
    monkeypatch.setattr(surfaces, "planar_group", lambda *a, **k: [dict(max_planar_shift_mm=0.101)])
    panels = surfaces.panels(m, max_merge_mm=0.10)
    assert len(panels) == 2 and all(q["max_planar_shift_mm"] == 0.0 for q in panels)


def test_stance_keeps_the_original_goal():
    path = [2.0, 3.0, 0.2, 90.0, 5.0]
    shifts, _, rays = requests(path)
    assert len(rays) == len(shifts) * 15 * 4
    native = np.full(len(rays), 0.18)
    target = native.copy()
    target[:180:4] = -1.0
    r = assess(path, dict(godot=native, mujoco=target))
    assert not r["original_supported"] and r["first_valid_shift_m"] == 0.375
    np.testing.assert_allclose(r["proposed"], [2, 3.375, 0.2, 90, 4.625])
    assert path == [2.0, 3.0, 0.2, 90.0, 5.0]


def test_stance_missing_or_invalid_support():
    p = [0.0, 0.0, 0.0, 0.0, 2.0]
    bad = np.full(60, -1.0)
    assert assess(p, dict(godot=bad))["proposed"] is None
    with pytest.raises(ValueError):
        assess(p, {})
    with pytest.raises(ValueError):
        assess(p, dict(godot=bad[:-1]))
    with pytest.raises(ValueError):
        requests([0, 1, 2, 3, 1])


def test_preserve_unpaired_triangle_only():
    c = dict(kind="ConcavePolygonShape3D", backface_collision=False, points=0, transform=IDENTITY)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    src = SimpleNamespace(read=lambda k: np.vstack([pts, pts]))
    gs, info = make_surface(c, src, None)
    assert info["two_sided_faces"] == 0 and info["duplicate_faces"] == 1
    assert gs[0]["approximation"] == "front_prism_4mm"
