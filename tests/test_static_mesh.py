"""The USD collision surface is part of the exported model, including its face topology."""

import hashlib
import json

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from grec.audit import audit
from grec.convert import export, hull
from grec.scene import write_json


def dense_slab():
    # Hundreds of vertices on two rings. A second hull fit may lose support.
    theta = np.arange(160) * (2 * np.pi / 160)
    v = np.column_stack([3 * np.cos(theta), np.sin(theta), np.full_like(theta, 1.5)])
    return dict(
        hull(np.vstack((v, v - [0, 0, 1.5]))), id="g", path="Static/Test", friction=0.6
    )


def stage_at(folder):
    stage = Usd.Stage.Open(str(folder / "scene.usdc"))
    return stage, stage.GetPrimAtPath("/World/Static/g")


def test_dense_static_mesh_keeps_triangles_and_can_replay_legacy(tmp_path):
    geom = dense_slab()
    new, old = tmp_path / "mesh", tmp_path / "old"
    export([geom], new, {})
    stage, prim = stage_at(new)
    assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none"
    assert audit(new)["serialization_ok"]
    assert audit(new)["usd_mesh"] == "triangles"
    export([geom], old, {}, usd_mesh="convex-hull")
    legacy, p = stage_at(old)
    assert UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() == "convexHull"
    for key in ("scene.xml", "shapes.json"):
        assert (old / key).read_bytes() == (new / key).read_bytes()
    # Reports from before the setting existed used convexHull for meshes.
    report = json.loads((old / "report.json").read_text())
    assert report.pop("usd_mesh") == "convex-hull"
    write_json(old / "report.json", report)
    assert audit(old)["serialization_ok"]


@pytest.mark.parametrize(
    "attribute", ["indices", "counts", "points", "approximation", "winding"]
)
def test_mesh_audit_catches_surface_drift_with_updated_checksum(tmp_path, attribute):
    export([dense_slab()], tmp_path, {})
    stage, p = stage_at(tmp_path)
    mesh = UsdGeom.Mesh(p)
    if attribute == "indices":
        idx = list(mesh.GetFaceVertexIndicesAttr().Get())
        idx[:3] = idx[:3][::-1]
        mesh.GetFaceVertexIndicesAttr().Set(idx)
    elif attribute == "counts":
        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        counts[:2] = [2, 4]
        mesh.GetFaceVertexCountsAttr().Set(counts)
    elif attribute == "points":
        points = list(mesh.GetPointsAttr().Get())
        points[0], points[1] = points[1], points[0]
        mesh.GetPointsAttr().Set(points)
    elif attribute == "winding":
        mesh.CreateOrientationAttr("leftHanded")
    else:
        UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Set("convexHull")
    stage.GetRootLayer().Save()
    report = json.loads((tmp_path / "report.json").read_text())
    report["sha256"]["scene.usdc"] = hashlib.sha256(
        (tmp_path / "scene.usdc").read_bytes()
    ).hexdigest()
    write_json(tmp_path / "report.json", report)
    result = audit(tmp_path)
    assert not result["serialization_ok"] and result["errors"][0][0] == "g"


def test_unknown_mesh_setting_is_not_silently_accepted(tmp_path):
    with pytest.raises(ValueError, match="USD"):
        export([dense_slab()], tmp_path, {}, usd_mesh="mistyped")


@pytest.fixture(scope="module")
def ordinary_arch(tmp_path_factory):
    import subprocess
    from pathlib import Path

    from grec.scene import Snapshot

    root = Path(__file__).resolve().parents[1]
    folder = tmp_path_factory.mktemp("arch")
    subprocess.run(
        [
            root / "scripts/snapshot.sh",
            root / "tests/fixture",
            "res://arch.tscn",
            folder,
            "6",
        ],
        check=True,
        timeout=60,
    )
    # Reuse the game engine's baked triangles as an ordinary imported trimesh.
    source = Snapshot(folder)
    del source.doc["colliders"][0]["original"]
    return source


@pytest.mark.parametrize("angle,mirror", [(0.0, 1.0), (0.37, 1.0), (0.37, -1.0)])
def test_ordinary_arch_retains_gap(ordinary_arch, tmp_path, angle, mirror):
    from copy import deepcopy

    from scipy.spatial.transform import Rotation

    from grec.clearance import envelope
    from grec.convert import convert

    source = deepcopy(ordinary_arch)
    c = source.doc["colliders"][0]
    rotation = Rotation.from_euler("y", angle).as_matrix()
    c["transform"][:3] = (rotation @ np.diag([mirror, 1.0, 1.0])).T.tolist()
    parts, report = convert(source)
    assert len(parts) == 3 and not report["issues"]
    assert all(g["kind"] == "box" for g in parts)
    assert sum(np.prod(g["size"]) for g in parts) == pytest.approx(1.6, abs=1e-5)
    y = np.array([-0.7, 0.0, 0.7])
    xy = np.array([-y * np.sin(angle), y * np.cos(angle)])
    flags, _ = envelope(xy[0], xy[1], np.zeros(3), parts)
    assert flags.tolist() == [True, False, True]
    assert report["approximations"] == {"orthogonal_axis_planes_1e-5m": 3}
    assert not report["mesh_warnings"]
    export(parts, tmp_path, report)
    assert audit(tmp_path)["serialization_ok"]
    # One unconditionally requested hull closes the same doorway.
    old, legacy = convert(source, mode="hull")
    assert envelope(xy[0], xy[1], np.zeros(3), old)[0].all()
    assert legacy["mesh_warnings"][0]["method"] == "whole_hull"


def test_open_shape_reported_without_inventing_volume(ordinary_arch):
    from copy import deepcopy

    from grec.convert import convert

    source = deepcopy(ordinary_arch)
    source.doc["colliders"][0]["points"][1] -= 36
    parts, report = convert(source)
    assert parts
    assert report["mesh_warnings"][0]["reason"] == "open_or_inconsistent"
    assert "source_volume_m3" not in report["mesh_warnings"][0]


def test_nonorthogonal_concavity_reported(ordinary_arch):
    from copy import deepcopy

    from grec.convert import convert

    source = deepcopy(ordinary_arch)
    source.doc["colliders"][0]["transform"][1][0] = 0.25
    parts, report = convert(source)
    assert len(parts) == 1 and parts[0]["kind"] == "mesh"
    warning = report["mesh_warnings"][0]
    assert warning["reason"] == "convex_fill"
    assert warning["source_volume_m3"] == pytest.approx(1.6, abs=1e-5)
    assert warning["hull_volume_m3"] == pytest.approx(2.0, abs=1e-5)
    assert warning["path"] == source.doc["colliders"][0]["path"]
