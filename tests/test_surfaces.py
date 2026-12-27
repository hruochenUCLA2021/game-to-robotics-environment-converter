"""Coverage checks for thin shells and optional vertical backing."""

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from shapely import Polygon, constrained_delaunay_triangles

from grec.anchor import collision_heights
from grec.audit import audit
from grec.backing import footprint
from grec.clearance import envelope
from grec.convert import bounds, convert, export
from grec.scene import C


def source(triangles, mirror=False):
    # Input is in Godot clockwise front winding after mapping to world coordinates.
    data = np.asarray(triangles).reshape(-1, 3) @ C
    transform = [[(-1 if mirror else 1), 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
    collider = dict(
        path="Surface",
        body="StaticBody3D",
        kind="ConcavePolygonShape3D",
        layer=1,
        mask=1,
        points=[0, 0],
        transform=transform,
        disabled=False,
    )
    return SimpleNamespace(
        doc=dict(
            source="res://surface.tscn",
            engine="4.7",
            colliders=[collider],
            visuals=[],
            warnings=[],
        ),
        read=lambda ref: data.copy(),
    )


def deck(h=0.0):
    return np.array(
        [
            [[-2.0, -2.0, h], [-2.0, 2.0, h], [2.0, 2.0, h]],
            [[-2.0, -2.0, h], [2.0, 2.0, h], [2.0, -2.0, h]],
        ]
    )


@pytest.mark.parametrize("mirror", [False, True])
def test_merge_only_coplanar_support_and_keep_top(mirror, tmp_path):
    snap = source(deck(2), mirror)
    basic, rep = convert(snap, mode="surface")
    assert len(basic) == 1 and rep["approximations"] == {"surface_prism_4mm": 1}
    assert bounds(basic[0])[:, 2] == pytest.approx([1.998, 2.002])
    backed, rep = convert(snap, mode="surface", support_depth_mm=10.0)
    assert len(backed) == 1 and rep["approximations"] == {"backed_surface": 1}
    assert bounds(backed[0])[:, 2] == pytest.approx([1.99, 2.0])
    assert rep["support_depth_mm"] == 10
    export(backed, tmp_path, rep)
    assert audit(tmp_path)["serialization_ok"]
    assert collision_heights(tmp_path, np.array([[0.1, 0.2, 4.0]]))[0] == pytest.approx(
        2.0
    )


def test_walls_ceilings_and_closed_boxes_do_not_receive_backing():
    ceiling = deck(4)[:, ::-1]
    wall = deck(1)[:, :, [2, 1, 0]]
    box = trimesh.creation.box()
    for triangle in (ceiling, wall, box.triangles):
        snap = source(triangle)
        a, _ = convert(snap, mode="surface")
        b, _ = convert(snap, mode="surface", support_depth_mm=10)
        assert len(a) == len(b) == 1 and b[0].get("approximation") != "backed_surface"
        np.testing.assert_allclose(bounds(a[0]), bounds(b[0]))


def test_backing_under_overpass_can_reduce_clearance():
    snap = source(deck(0.558))
    thin, _ = convert(snap, mode="surface")
    deep, _ = convert(snap, mode="surface", support_depth_mm=10)
    x = y = z = np.array([0.0])
    assert not envelope(x, y, z, thin)[0].any()
    assert envelope(x, y, z, deep)[0].all()


def auto(snap, **kw):
    return convert(
        snap, mode="surface", align_front=True, support_depth_mm="auto", **kw
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_automatic_lower_passage_guard(reverse, tmp_path):
    sheets = [deck(0), deck(0.558)]
    if reverse:
        sheets.reverse()
    snap = source(np.concatenate(sheets))
    snap.doc["colliders"][0]["backface_collision"] = False
    surfaces, report = auto(snap)
    assert not any("_backing" in g for g in surfaces)
    assert report["auto_support"]["counts"] == {
        "backed": 1,
        "possible_lower_surface": 1,
    }
    floor, bridge = sorted(surfaces, key=lambda g: g["pos"][2])
    assert bounds(floor)[:, 2] == pytest.approx([-0.020, 0])
    assert bounds(bridge)[:, 2] == pytest.approx([0.554, 0.558])
    decision = next(
        r for r in report["auto_support"]["decisions"] if r["id"] == bridge["id"]
    )
    assert decision["examples"] == [floor["id"]]
    assert not envelope(*[np.array([0.0])] * 3, surfaces)[0].any()
    export(surfaces, tmp_path, report, usd_mesh="source", source_snapshot=snap)
    assert audit(tmp_path)["serialization_ok"]


def test_automatic_backing_requires_coverage_and_known_front():
    snap = source(deck())
    for backface in (True, None):
        snap.doc["colliders"][0]["backface_collision"] = backface
        groups, report = auto(snap)
        assert report["auto_support"]["considered"] == 0
        assert groups[0]["approximation"] == "surface_prism_4mm"
    snap.doc["colliders"][0]["backface_collision"] = False
    snap.doc["warnings"] = ["partial source"]
    groups, report = auto(snap)
    assert groups[0]["approximation"] == "front_prism_4mm"
    assert report["auto_support"]["counts"] == {"incomplete_export": 1}
    with pytest.raises(ValueError, match="uncropped"):
        auto(snap, roi=np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]))
    with pytest.raises(ValueError, match="front alignment"):
        convert(snap, mode="surface", support_depth_mm="auto")


def test_separate_body_below_a_sheet_protects_its_clearance():
    snap = source(deck(0.558))
    c = snap.doc["colliders"][0]
    c["backface_collision"] = False
    slab = dict(
        c,
        kind="BoxShape3D",
        path="Floor",
        size=[0.8, 0.2, 2.0],
        transform=[*c["transform"][:3], [0.0, -0.1, 0.0]],
    )
    del slab["points"]
    snap.doc["colliders"].append(slab)
    groups, report = auto(snap)
    assert report["auto_support"]["counts"] == {"possible_lower_surface": 1}
    assert groups[0]["approximation"] == "front_prism_4mm"
    slab["transform"][-1] = [5.0, -0.1, 0.0]
    groups, report = auto(snap)
    assert report["auto_support"]["counts"] == {"backed": 1}
    assert groups[0]["approximation"] == "backed_surface"


def test_open_sheet_does_not_close_hole():
    shape = Polygon(
        [(-4.0, -3.0), (4.0, -3.0), (4.0, 3.0), (-4.0, 3.0)],
        [[(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]],
    )
    coords = np.array(
        [
            np.array(t.exterior.coords)[:3]
            for t in constrained_delaunay_triangles(shape).geoms
        ]
    )
    panels_3d = np.column_stack(
        [coords.reshape(-1, 2), np.zeros(coords.size // 2).reshape(-1, 1)]
    ).reshape(-1, 3, 3)
    snap = source(panels_3d)
    parts, rep = convert(snap, mode="surface")
    assert 1 < len(parts) < len(coords) and not rep["issues"]
    blocked, _ = envelope(
        np.array([-2.0, 0.0, 2.0]), np.zeros(3), np.full(3, -0.2), parts
    )
    assert blocked.tolist() == [True, False, True]


@pytest.mark.parametrize(
    "mode,depth",
    [("surface", float("inf")), ("surface", -5), ("surface", 0), ("layered", 10)],
)
def test_depth_requires_surface_mode_and_positive_number(mode, depth):
    with pytest.raises(ValueError, match="depth"):
        convert(source(deck()), mode=mode, support_depth_mm=depth)


def test_panel_budget_cannot_silently_change_to_one_hull(monkeypatch):
    import grec.convert
    import grec.surfaces

    monkeypatch.setattr(grec.surfaces, "MAX_TRIANGLES", 1)
    parts, report = grec.convert.convert(source(deck()), mode="surface")
    assert not parts and len(report["issues"]) == 1
    assert report["collision_decisions"][0]["status"] == "error"


@pytest.mark.parametrize("edge", [False, True])
@pytest.mark.parametrize("mirror,slope", [(False, 0.0), (False, 0.025), (True, -0.025)])
def test_local_backing_preserves_underpass_and_measured_top(
    tmp_path, edge, mirror, slope
):
    h = 0.558
    upper = deck(h)
    upper[:, :, 2] += upper[:, :, 0] * slope
    snap = source(upper, mirror)
    surface = snap.doc["colliders"][0]
    surface["backface_collision"] = False
    x = 1.75 if edge else 0.0
    under = dict(
        surface,
        kind="BoxShape3D",
        path="Underpass",
        size=[1.0, 0.2, 1.25],
        transform=[*surface["transform"][:3], [x, -0.1, 0.0]],
    )
    del under["points"]
    snap.doc["colliders"].append(under)
    shapes, report = convert(
        snap, mode="surface", align_front=True, support_depth_mm="local"
    )
    info = report["auto_support"]
    assert info["counts"] == {"partly_backed": 1}
    r = info["decisions"][0]
    assert 1.8 < r["backed_area_m2"] < r["projected_area_m2"]
    assert 2 <= len(r["parts"]) <= 32
    assert info["extra_parts"] == len(r["parts"]) - 1
    assert len({q["id"] for q in shapes}) == len(shapes)
    bridge = [q for q in shapes if q["path"] == "Surface"]
    assert (
        [q["id"] for q in bridge]
        == r["parts"]
        == report["collision_decisions"][0]["ids"]
    )
    assert not any("_section" in q or "_backing" in q for q in shapes)
    risk = footprint(next(q for q in shapes if q["path"] == "Underpass"))[0]
    for part in bridge:
        if part["approximation"] == "backed_surface":
            assert footprint(part)[0].distance(risk) >= 0.001
    if not slope:
        a, b = np.meshgrid(
            np.linspace(x - 0.45, min(x + 0.45, 1.99), 11), np.linspace(-0.6, 0.6, 11)
        )
        assert not envelope(a, b, np.zeros_like(a), bridge)[0].any()
        assert envelope(np.array([-1.0]), np.array([0.0]), np.array([0.0]), bridge)[
            0
        ].all()
    export(shapes, tmp_path, report, usd_mesh="auto", source_snapshot=snap)
    assert audit(tmp_path)["serialization_ok"]
    u, v = np.meshgrid(np.linspace(-1.91, 1.91, 37), np.linspace(-1.91, 1.91, 31))
    starts = np.column_stack([u.ravel(), v.ravel(), np.full(u.size, 2.0)])
    top = collision_heights(tmp_path, starts)
    expected = h + slope * starts[:, 0] * (-1 if mirror else 1)
    np.testing.assert_allclose(top, expected, rtol=0, atol=0.00005)


def test_local_backing_falls_back_when_unsupported_or_over_budget(monkeypatch):
    for lower, reason in [
        (deck(0), "possible_lower_surface"),
        (deck(0) * 0.4, "possible_lower_surface"),
    ]:
        snap = source(np.concatenate([deck(0.558), lower]))
        snap.doc["colliders"][0]["backface_collision"] = False
        monkeypatch.setattr("grec.backing.MAX_EXTRA_PARTS", 0)
        shapes, report = convert(
            snap, mode="surface", align_front=True, support_depth_mm="local"
        )
        assert reason in report["auto_support"]["counts"]
        assert len(shapes) == 2 and all("_section" not in g for g in shapes)
        snap.doc["warnings"] = ["missing terrain"]
        shapes, report = convert(
            snap, mode="surface", align_front=True, support_depth_mm="local"
        )
        assert report["auto_support"]["counts"] == {"incomplete_export": 2}
        assert all(g["approximation"] == "front_prism_4mm" for g in shapes)


def test_loaded_internal_seams_have_upward_normals_for_penetrating_foot(tmp_path):
    # A vertical shared side can clamp a soft sphere even when all support
    # rays agree. Force an enclosed thin patch and probe the actual MJCF.
    from itertools import combinations

    import mujoco as mj
    from shapely import MultiPoint

    h = 0.558
    snap = source(np.concatenate([deck(h), deck(0.0) * 0.25]))
    snap.doc["colliders"][0]["backface_collision"] = False
    shapes, report = convert(
        snap, mode="surface", align_front=True, support_depth_mm="local"
    )
    tops = []
    for part in shapes:
        if not part.get("split_from"):
            continue
        pts = np.asarray(part["vertices"]) + part["pos"]
        tops.append(MultiPoint(pts[np.abs(pts[:, 2] - h) < 1.0e-7, :2]).convex_hull)
    export(shapes, tmp_path, report)
    scene = (
        (tmp_path / "scene.xml")
        .read_text()
        .replace(
            "</worldbody>",
            '<body><freejoint/><geom name="probe" type="sphere" size=".022"/></body></worldbody>',
        )
    )
    model = mj.MjModel.from_xml_string(scene)
    state = mj.MjData(model)
    probe = model.geom("probe").id
    checked = 0
    for first, second in combinations(tops, 2):
        edge = first.boundary.intersection(second.boundary)
        if edge.length < 0.2:
            continue
        p = edge.interpolate(0.5, normalized=True)
        state.qpos[:3] = [p.x, p.y, h - 0.001]
        mj.mj_forward(model, state)
        normals = []
        for c in state.contact:
            if probe in c.geom:
                normals.append(float(c.frame[2]) * (1 if probe == c.geom[1] else -1))
        assert len(normals) >= 2 and min(normals) > 0.85, normals
        checked += 1
    assert checked >= 4


def cross_tiles(xy):
    from grec.convert import box

    shapes = []
    rows = []
    for i, (x, y) in enumerate(xy):
        part = box([x, y, -0.5], [20, 20, 1])
        part.update(
            id=f"tile{i}",
            path=f"Node{i}",
            layer=1,
            friction=0.8,
            material_source="default",
            source="ConcavePolygonShape3D",
        )
        rows.append(dict(ids=[part["id"]], status="exported", kind=part["source"]))
        shapes.append(part)
    return shapes, rows


def test_guarded_cross_preserves_empty_corners_and_outer_rays(tmp_path):
    from grec.backing import guard_box_seams
    from grec.convert import write_mjcf

    pieces, rows = cross_tiles([(0, 0), (-20, 0), (20, 0), (0, -20), (0, 20)])
    result = guard_box_seams(pieces, rows)
    assert result["status"] == "applied" and len(result["parts"]) == 5
    assert all(row["max_axis_shift_m"] < 2e-6 for row in result["parts"])
    assert all(v["kind"] == "mesh" for v in pieces)
    write_mjcf(pieces, tmp_path / "scene.xml")
    rim = np.array(
        [
            [x, y, 1.0]
            for x in [-10, 10]
            for y in [-29.0, -21.0, -10.0, 0.0, 10.0, 21.0, 29.0]
        ]
    )
    starts = np.vstack([rim, rim[:, [1, 0, 2]]])
    np.testing.assert_allclose(collision_heights(tmp_path, starts), 0.0, atol=1e-5)
    outside = np.array(
        [[a * 10.0001, b * 10.0001, 1.0] for a in (-1, 1) for b in (-1, 1)]
    )
    assert not np.isfinite(collision_heights(tmp_path, outside)).any()
    blocked, _ = envelope(
        outside[:, 0],
        outside[:, 1],
        np.full(len(outside), -1.0),
        pieces,
        low=0.0,
        high=1.0,
    )
    assert not blocked.any()


@pytest.mark.parametrize(
    "kind",
    [
        "gap",
        "yaw",
        "layer",
        "friction",
        "material",
        "frozen",
        "partial",
        "authored_box",
        "different_heights",
        "composite",
        "duplicate",
    ],
)
def test_seam_eligibility_requires_an_unambiguous_complete_match(kind):
    from scipy.spatial.transform import Rotation

    from grec.backing import guard_box_seams

    pieces, rows = cross_tiles([(0.0, 0.0), (20.0, 0.0)])
    if kind == "gap":
        pieces[0]["pos"][0] -= 0.0001
    if kind == "yaw":
        pieces[1]["quat"] = np.roll(Rotation.from_euler("z", 0.01).as_quat(), 1)
    if kind == "layer":
        pieces[1]["layer"] = 2
    if kind == "friction":
        pieces[1]["friction"] = 0.9
    if kind == "material":
        pieces[1]["material_source"] = "override"
    if kind == "frozen":
        rows[1]["frozen"] = True
    if kind == "partial":
        rows[1]["partial_selection"] = True
    if kind == "authored_box":
        rows[1]["kind"] = "BoxShape3D"
    if kind == "different_heights":
        pieces[1]["pos"][2] += 0.01
    if kind == "composite":
        rows[1]["ids"].append("other")
    if kind == "duplicate":
        pieces, rows = cross_tiles([(0.0, 0.0), (20.0, 0.0), (20.0, 0.0)])
    assert not guard_box_seams(pieces, rows)["parts"]
    assert all(g["kind"] == "box" for g in pieces)
