"""A source surface is not interchangeable with a thick collision proxy."""

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from grec.audit import audit
from grec.convert import bounds, convert, export
from grec.merge import merge_model
from grec.route import check_flat
from grec.scene import C, Snapshot, write_json
from grec.source_mesh import surface_hits
from grec.verification import verified_input

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sides(tmp_path_factory):
    d = tmp_path_factory.mktemp("sides")
    subprocess.run(
        [
            ROOT / "scripts/snapshot.sh",
            ROOT / "tests/fixture",
            "res://sides.tscn",
            d / "source",
        ],
        check=True,
        timeout=45,
    )
    return Snapshot(d / "source")


def artificial(faces, *, mirror=False, both=False):
    c = dict(
        path="Node",
        kind="ConcavePolygonShape3D",
        backface_collision=both,
        transform=[[(-1 if mirror else 1), 0, 0], [0, 1, 0], [0, 0, 1], [3, -2, 0]],
        layer=1,
        disabled=False,
        points=[0, 0],
        body="StaticBody3D",
    )
    data = np.asarray(faces).reshape(-1, 3) @ C
    return SimpleNamespace(
        read=lambda span: data.copy(),
        doc=dict(
            source="res://test.tscn",
            engine="4.7",
            colliders=[c],
            visuals=[],
            warnings=[],
        ),
    )


def deck():
    return np.array(
        [
            [[-2.0, -2.0, 0], [-2, 2, 0], [2, 2, 0]],
            [[-2.0, -2.0, 0], [2, 2, 0], [2, -2, 0]],
        ]
    )


@pytest.mark.parametrize("height,expected", [(1.0, 1), (2.0, 1), (4.0, 3), (10.0, 3)])
def test_auto_preserves_single_box_faces_on_tall_decks(tmp_path, height, expected):
    import trimesh

    cube = trimesh.creation.box(extents=(12.0, 12.0, height))
    snap = artificial(cube.triangles[:, ::-1])
    groups, info = convert(snap, mode="surface")
    assert len(groups) == 1
    export(groups, tmp_path, info, usd_mesh="auto", source_snapshot=snap)
    rec = read(tmp_path / "report.json")["usd_source"]
    assert not rec["box_sources"] and rec["compact_z_limit_m"] == 2.0
    assert rec["authored_triangles"] == rec["source_triangles"] == 12
    assert rec["usd_mesh_prims"] == expected
    check = audit(tmp_path)
    write_json(tmp_path / "audit.json", check)
    assert check["serialization_ok"] and verified_input(tmp_path)
    stage = Usd.Stage.Open(str(tmp_path / "scene.usdc"))
    mesh_prims = [
        UsdGeom.Mesh(prim) for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)
    ]
    assert len(mesh_prims) == expected
    assert sum(len(m.GetFaceVertexCountsAttr().Get()) for m in mesh_prims) == 12


def read(path):
    return json.loads(path.read_text())


def produce(snap, d, **kw):
    shapes, rep = convert(snap, mode="surface", align_front=True, **kw)
    export(shapes, d, rep, usd_mesh="source", source_snapshot=snap)
    result = audit(d)
    write_json(d / "audit.json", result)
    assert result["serialization_ok"], result["errors"][:2]
    return shapes, rep, read(d / "usd_meshes.json")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("both", [False, True])
def test_front_alignment_and_static_winding(mirror, both, tmp_path):
    snap = artificial(deck(), mirror=mirror, both=both)
    shapes, report, meshes = produce(snap, tmp_path)
    assert report["usd_source"]["two_sided"] == int(both)
    assert len(meshes) == 1 and len(meshes[0]["faces"]) == 2 + 2 * both
    assert bounds(shapes[0])[:, 2] == pytest.approx(
        [-2.002, -1.998] if both else [-2.004, -2]
    )
    hits, back = surface_hits(
        meshes, [[[3.4, 0, -1], [3.4, 0, -3]], [[3.4, 0, -3], [3.4, 0, -1]]]
    )
    assert hits[0] == 1 and back[1] == 1
    assert np.isfinite(hits[1]) == both
    assert verified_input(tmp_path)["usd_meshes.json"]


def test_live_sides_trigger_and_missing_support(sides, tmp_path):
    solids, report, meshes = produce(sides, tmp_path)
    assert report["skipped"]["Area3D"] == 1
    assert len(solids) == 4 and len(meshes) == 3
    assert [m["backface_collision"] for m in meshes] == [False, True, False]
    assert not any(m["path"].endswith("Pickup") for m in meshes)
    assert check_flat(sides, tmp_path, [-1.5, 0.0, 0, 0, 3])["eligible"]
    # Visual art and solid MJCF proxies cover the third deck. Its front points down.
    bad = check_flat(sides, tmp_path, [10.5, 0.0, 0, 0, 3])
    assert bad["visual_support_ok"] and not bad["mjcf"]["missing"]
    assert bad["usd_geometry"]["missing"] == bad["n"]
    assert bad["reasons"] == ["usd_geometry_missing"]
    assert not (tmp_path / "route.json").exists()


def test_sidecar_replaces_many_mj_parts_and_survives_merge(tmp_path):
    snap = artificial(np.vstack([deck(), deck() + [6, 0, 0]]))
    parts, report, meshes = produce(snap, tmp_path / "raw")
    assert len(parts) == 2 and report["usd_reloaded"] == 1
    assert meshes[0]["replaces"] == [g["id"] for g in parts]
    merge_model(tmp_path / "raw", tmp_path / "merged")
    assert read(tmp_path / "merged/usd_meshes.json") == meshes
    assert audit(tmp_path / "merged")["serialization_ok"]
    export(parts, tmp_path / "baseline", report.copy(), usd_mesh="triangles")
    for name in ("shapes.json", "scene.xml"):
        assert (tmp_path / "raw" / name).read_bytes() == (
            tmp_path / "baseline" / name
        ).read_bytes()


def test_roi_layer_and_legacy_do_not_reintroduce_surfaces(tmp_path):
    snap = artificial(np.vstack([deck(), deck() + [6, 0, 0]]))
    p, report, m = produce(
        snap, tmp_path / "crop", roi=np.array([[1, -2, -4], [4, 2, 0]])
    )
    assert len(p) == 1 and not m
    assert (
        report["usd_source"]["retained_proxies"][0]["reason"] == "partial ROI selection"
    )
    c = snap.doc["colliders"][0]
    del c["backface_collision"]
    snap.doc["colliders"].extend(
        [dict(c, layer=2), dict(c, disabled=True), dict(c, body="Area3D")]
    )
    p, report, m = produce(snap, tmp_path / "old")
    assert len(p) == 2 and not m
    assert "recapture" in report["usd_source"]["retained_proxies"][0]["reason"]
    assert all(g["approximation"] == "surface_prism_4mm" for g in p)
    assert report["skipped"] == dict(disabled=1, layer=1, Area3D=1)


@pytest.mark.parametrize(
    "bad", ["winding", "mapping", "file", "underlying", "physical_side", "source_id"]
)
def test_audit_checks_each_target_even_when_counts_differ(tmp_path, bad):
    snap = artificial(np.vstack([deck(), deck() + [6, 0, 0]]), both=True)
    _, _, meshes = produce(snap, tmp_path)
    name = "usd_meshes.json"
    if bad == "file":
        (tmp_path / name).rename(tmp_path / "missing")
        with pytest.raises(ValueError, match="usd_meshes"):
            verified_input(tmp_path)
        assert not audit(tmp_path)["serialization_ok"]
        return
    if bad == "underlying":
        name = "scene.xml"
        f = tmp_path / name
        f.write_text(f.read_text().replace('friction="0.8', 'friction="0.2', 1))
    elif bad in ("physical_side", "source_id"):
        name = "scene.usdc"
        stage = Usd.Stage.Open(str(tmp_path / name))
        p = UsdGeom.Mesh.Get(stage, "/World/Static/" + meshes[0]["id"])
        if bad == "physical_side":
            indices = list(p.GetFaceVertexIndicesAttr().Get())
            indices[:3] = indices[:3][::-1]
            p.GetFaceVertexIndicesAttr().Set(indices)
        else:
            p.GetPrim().SetCustomDataByKey("godotCollider", 5)
        stage.GetRootLayer().Save()
    else:
        if bad == "winding":
            meshes[0]["faces"][-1].reverse()
        else:
            meshes[0]["replaces"].pop()
        write_json(tmp_path / name, meshes)
    with pytest.raises(ValueError, match="changed"):
        verified_input(tmp_path)
    rep = read(tmp_path / "report.json")
    rep["sha256"][name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    write_json(tmp_path / "report.json", rep)
    assert not audit(tmp_path)["serialization_ok"]


def test_unknown_origin_rejected(tmp_path):
    snap = artificial(deck())
    with pytest.raises(ValueError, match="surface"):
        convert(snap, align_front=True)
    p, rep = convert(snap, mode="surface")
    with pytest.raises(ValueError, match="snapshot"):
        export(p, tmp_path, rep, usd_mesh="source")


def test_partition_preserves_triangles_and_both_windings(tmp_path):
    from grec.source_mesh import level_parts

    deformed = deck() + [10, 0, 2.0]
    deformed[1, 1, 2] += 0.25
    # Each deck has two triangles at the same height.
    faces = np.vstack([deck(), deck() + [6, 0, 1], deformed])
    snap = artificial(faces, both=True)
    _, report, meshes = produce(snap, tmp_path)
    assert report["usd_source"]["usd_mesh_prims"] == 3

    def geometry(g):
        return sorted(
            tuple(face.ravel())
            for face in np.asarray(g["vertices"])[np.asarray(g["faces"])]
        )

    assert geometry(meshes[0]) == sorted(
        face for part in level_parts(meshes[0]) for face in geometry(part)
    )


def test_first_back_and_inside_are_diagnostics_only(sides, tmp_path, monkeypatch):
    import sys

    from research.ray_check import main

    produce(sides, tmp_path)
    query = tmp_path / "queries.json"
    rays = [
        [[0.3, 0, -1], [0.3, 0, 1]],
        [[0.3, 0, 1], [0.3, 0, -1]],
        [[18, 0, -0.15], [18, 0, 1]],
    ]
    write_json(query, rays)
    folder = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ray_check",
            str(tmp_path),
            "--project",
            str(ROOT / "tests/fixture"),
            "--queries",
            str(query),
            "--out",
            str(folder),
        ],
    )
    main()
    rep = read(folder / "summary.json")
    assert rep["comparisons"]["godot_to_mujoco"]["n"] == 3
    assert rep["source_faces"]["comparisons"]["godot_to_mujoco"]["examples"] == [0]
    assert rep["hit_from_inside"]["zero_distance_hits"] == 1
    assert read(folder / "godot.json")[-1][0] == -1
    assert read(folder / "godot_inside.json")[-1][0] == 0


def test_spatial_chunks_keep_flat_decks_and_preserve_both_sides(monkeypatch, tmp_path):
    from grec import source_mesh

    monkeypatch.setattr(source_mesh, "MAX_SPATIAL_FACES", 2)
    walls = np.vstack([deck()[:, :, [2, 1, 0]] + [i * 5, 0, 0] for i in range(4)])
    s = artificial(np.vstack([deck() + [-6.0, 0.0, 1.0], walls]), both=True)
    _, rep, meshes = produce(s, tmp_path)
    assert rep["usd_source"]["spatial_face_limit"] == 2
    blocks = source_mesh.level_parts(meshes[0])
    assert len(blocks) == 5 and all(len(b["faces"]) == 4 for b in blocks)

    def coords(g):
        return [
            tuple(t.ravel()) for t in np.asarray(g["vertices"])[np.asarray(g["faces"])]
        ]

    assert sorted(coords(meshes[0])) == sorted(
        face for b in blocks for face in coords(b)
    )
    monkeypatch.setattr(source_mesh, "MAX_SPATIAL_FACES", 999)
    assert audit(tmp_path)["serialization_ok"]  # use the saved grouping policy
