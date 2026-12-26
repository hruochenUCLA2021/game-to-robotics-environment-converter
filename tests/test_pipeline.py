"""Regression tests. They use our analytic level, no external game or Go2 weights."""

from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from grec.audit import audit
from grec.scene import Snapshot, pose
from grec.convert import box, bounds, convert, export, frame
from grec.primitives import proposed
from grec.terrain import heightfield, mesh, identify
from grec.clearance import envelope
from grec.route import check_flat
from grec.support import rectangles, select_route
from research.fixture_metrics import metrics

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    folder = tmp_path_factory.mktemp("capture")
    subprocess.run(
        [
            str(BASE / "scripts/snapshot.sh"),
            str(BASE / "tests/fixture"),
            "res://metric.tscn",
            str(folder),
        ],
        check=True,
        timeout=90,
    )
    return Snapshot(folder)


def test_basis():
    a, t = pose({"transform": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 2, 3]]})
    assert np.allclose(t, [1, -3, 2]) and np.allclose(a @ [0, 0, -1], [0, 1, 0])
    assert np.isclose(np.linalg.det(a), 1)


@pytest.mark.parametrize("span", [[-1, 12], [0, 13], [2**48, 0], [0, -12]])
def test_bad_spans(snap, span):
    with pytest.raises(ValueError):
        snap.read(span)


def test_frame_and_reflection():
    shape = box([1, 2, 3], [4, 2, 2], np.diag([-2, 1, 1]))
    assert np.allclose(bounds(shape), [[-3, 1, 2], [5, 3, 4]])
    with pytest.raises(ValueError):
        frame(np.zeros((3, 3)), np.zeros(3))
    with pytest.raises(ValueError):
        frame(np.array([[1, 0.1, 0], [0, 1, 0], [0, 0, 1]]), np.zeros(3))


@pytest.mark.parametrize(
    "mode,expected", [("hull", 0.0), ("components", 1.0), ("repair", 1.0)]
)
def test_gate(snap, tmp_path, mode, expected):
    gs, rep = proposed(snap) if mode == "repair" else convert(snap, mode=mode)
    assert not rep["issues"] and rep["skipped"] == {"disabled": 1}
    export(gs, tmp_path, rep)
    assert audit(tmp_path)["serialization_ok"]
    r = metrics(mj.MjModel.from_xml_path(str(tmp_path / "scene.xml")))
    assert r["gap_m"] == pytest.approx(expected)
    assert [
        r[k] for k in ["boundary_m", "nested_m", "scaled_m", "disabled_m"]
    ] == pytest.approx([1, 1, 2, 0], abs=1e-5)
    assert r["slope_max_mm"] < 0.001
    if mode == "repair":
        assert r["step_mae_mm"] < 0.001 and r["cylinder_m"] == pytest.approx(2)
        assert {c["operation"] for c in rep["changes"]} == {
            "review_only",
            "add",
            "replace",
        }
    else:
        assert r["step_mae_mm"] == pytest.approx(50, abs=0.001) and r[
            "cylinder_m"
        ] == pytest.approx(0.0)
    line = check_flat(snap, tmp_path, [-1.9, 0.0, 0.0, 0.0, 3.8])
    assert line["eligible"] == bool(expected)
    assert (line["blocked"] > 0) == (mode == "hull")


def test_audit_catches_drift(snap, tmp_path):
    gs, rep = convert(snap)
    export(gs, tmp_path, rep)
    target = tmp_path / "scene.xml"
    xml = ET.parse(target)
    xml.find("worldbody/geom").set("pos", "0 0 -2")
    xml.write(target)
    check = audit(tmp_path)
    assert not check["serialization_ok"] and len(check["errors"]) >= 2


def test_overlap_interior():
    basis = Rotation.from_euler("z", 35, degrees=True).as_matrix()
    g = dict(box([0, 0, 0.2], [1.0, 0.3, 0.6], basis), id="arch")
    overlap, ids = envelope(
        np.array([0.0, 3.0, 0.4]), np.array([0.0, 0.0, -0.1]), np.zeros(3), [g]
    )
    assert overlap.tolist() == [True, False, False] and ids == {"arch": 1}


def test_grid_winding_and_height(tmp_path):
    xs = np.arange(7, dtype=float)
    ys = np.arange(5, dtype=float)
    z = ys[:, None] * 0.2 + xs[None, :] ** 2 * 0.01
    grid = heightfield(xs, ys, z)
    v, f = mesh(grid)
    other = identify((v + grid["pos"])[f].reshape(-1, 3))
    assert np.allclose(other["grid"], grid["grid"])
    export([dict(other, id="t", path="terrain", friction=0.7)], tmp_path, {})
    assert audit(tmp_path)["serialization_ok"]
    model = mj.MjModel.from_xml_path(str(tmp_path / "scene.xml"))
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    distance = mj.mj_ray(
        model,
        d,
        np.array([2.0, 3.0, 2.0]),
        np.array([0.0, 0.0, -1.0]),
        None,
        1,
        -1,
        np.empty(1, np.int32),
    )
    assert 2.0 - distance == pytest.approx(z[3, 2], abs=1e-6)
    broken = f.copy()
    broken[0] = [0, 1, 7]
    with pytest.raises(ValueError):
        identify(v[broken].reshape(-1, 3))
    with pytest.raises(ValueError):
        heightfield(xs, ys, z * np.nan)
    with pytest.raises(ValueError):
        heightfield([0, 1, 3], ys, z[:, :3])


def test_sparse_holes():
    mask = np.random.default_rng(9).random((20, 16)) > 0.3
    recovered = np.zeros(mask.shape, int)
    for a, b, i, j in rectangles(mask):
        recovered[i:j, a:b] += 1
    np.testing.assert_array_equal(mask, recovered)
    xx, yy = np.meshgrid(np.arange(16) * 0.1, np.arange(20) * 0.1)
    with pytest.raises(ValueError):
        select_route(mask & False, xx, yy, 0.1)


def test_no_geometry_is_failure(snap, tmp_path):
    gs, rep = convert(snap, layer=2)
    assert not gs
    with pytest.raises(ValueError):
        export(gs, tmp_path, rep)
    assert (tmp_path / "report.json").is_file() and not (
        tmp_path / "scene.xml"
    ).exists()


def test_rotation_and_dimensions_primitive(tmp_path):
    from grec.convert import proxies

    for kind in ["CapsuleShape3D", "CylinderShape3D", "SphereShape3D"]:
        c = {
            "kind": kind,
            "transform": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 2, 3]],
            "height": 1.2,
            "radius": 0.2,
        }
        g = proxies(c, None, "components")[0]
        assert np.allclose(g["pos"], [1, -3, 2])
        if kind != "SphereShape3D":
            assert bounds(g)[:, 2] == pytest.approx([1.4, 2.6])
        export([dict(g, id="fixture", path="Node", friction=0.6)], tmp_path / kind, {})
        assert audit(tmp_path / kind)["serialization_ok"]


def test_csg_bake_does_not_seal_arch(tmp_path):
    def get(name, frames):
        folder = tmp_path / name
        subprocess.run(
            [
                str(BASE / "scripts/snapshot.sh"),
                str(BASE / "tests/fixture"),
                "res://arch.tscn",
                str(folder),
                str(frames),
            ],
            check=True,
            timeout=90,
        )
        return Snapshot(folder)

    static = get("detached", 0)
    assert len(static.doc["warnings"]) == 1 and not static.doc["colliders"]
    baked = get("runtime", 6)
    assert len(baked.doc["colliders"]) == 1
    assert len(baked.doc["visuals"]) == 1
    parts, report = convert(baked)
    assert len(parts) == 3 and not report["issues"]
    assert sum(np.prod(g["size"]) for g in parts) == pytest.approx(1.6, abs=1e-5)
    blocked, _ = envelope(np.zeros(3), np.array([-0.7, 0.0, 0.7]), np.zeros(3), parts)
    assert blocked.tolist() == [True, False, True]


def test_reject_open_or_rotated_boolean():
    import trimesh
    from grec.orthogonal import boxes_for_surface

    m = trimesh.creation.box()
    with pytest.raises(ValueError):
        boxes_for_surface(m.triangles[:-1].reshape(-1, 3))
    r = Rotation.from_euler("z", 0.33).as_matrix()
    with pytest.raises(ValueError):
        boxes_for_surface(m.triangles.reshape(-1, 3) @ r)


def test_side_hole_cannot_be_sealed():
    from grec.slab import rectangular_cover

    class Tiles:
        def visible(self):
            for i, x in enumerate((0.0, 1.5)):
                v = np.array(
                    [[x, 0, 0], [x + 1.0, 0.0, 0], [x + 1.0, 1.0, 0], [x, 1.0, 0]]
                )
                yield {"path": str(i)}, None, v, np.array([[0, 1, 2], [0, 2, 3]])

    with pytest.raises(ValueError):
        rectangular_cover(Tiles(), ["0", "1"], 0.0)


def test_spawn_selection_cannot_jump_to_another_room():
    from grec.anchor import through_spawn

    valid = np.ones((101, 101), bool)
    valid[49:52, 49:52] = False
    with pytest.raises(ValueError):
        through_spawn(valid, 0.10, 50)
    valid[:] = True
    length, deg, t0, clear = through_spawn(valid, 0.1, 50)
    assert t0 <= 0 <= t0 + length and 3 <= length <= 16
    assert clear[50, 50] > 4.9 and deg >= 0


def test_zero_width_and_nonuniform_capsules():
    from grec.convert import proxies

    c = {
        "kind": "CapsuleShape3D",
        "transform": [[1, 0, 0], [0, 2, 0], [0, 0, 1], [1, 2, 3]],
        "height": 1.2,
        "radius": 0.2,
    }
    with pytest.raises(ValueError):
        proxies(c, None, "components")


def test_asset_hash_and_bad_route(snap, tmp_path):
    gs, rep = convert(snap)
    export(gs, tmp_path, rep)
    with pytest.raises(ValueError):
        check_flat(snap, tmp_path, [0, 0, 0, 90, 0])
    with pytest.raises(ValueError):
        check_flat(snap, tmp_path, [0, 0, 0, 90, float("inf")])


def test_merge_has_no_side_effects_on_holes_friction_or_layers():
    from grec.merge import simplify

    def tile(i, j, **kwargs):
        return dict(
            box([i, j, 0.2], [1.0, 1.0, 0.4]),
            id=f"{i}_{j}",
            path="Floor",
            friction=kwargs.get("mu", 0.8),
            layer=kwargs.get("layer", 1),
        )

    gs = [tile(i, j) for j in range(3) for i in range(3)]
    out, history = simplify(gs)
    assert len(out) == len(history) == 1 and len(history[0]["inputs"]) == 9
    assert np.allclose(out[0]["size"], [3, 3, 0.4])
    for cases in [
        gs[:4] + gs[5:],
        [tile(0, 0), tile(1, 0, mu=0.9)],
        [tile(0, 0), tile(1, 0, layer=2)],
        [tile(0, 0), tile(0.5, 0)],
        [tile(0, 0), tile(1.000001, 0)],
    ]:
        after, log = simplify(cases)
        assert not log and [row["id"] for row in after] == [row["id"] for row in cases]
