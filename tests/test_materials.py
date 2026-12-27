"""Different instances of a shared mesh can override any of its base materials."""

import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from grec.appearance import build
from grec.convert import convert, export
from grec.scene import Snapshot
from grec.verification import model_digests


def test_visible_materials_match_both_files_without_affecting_solids(tmp_path):
    root = Path(__file__).resolve().parents[1]
    project = root / "tests/fixture"
    source = tmp_path / "src"
    subprocess.run(
        [root / "scripts/snapshot.sh", project, "res://materials.tscn", source],
        check=True,
        timeout=50,
    )
    snap = Snapshot(source)
    assert len(snap.doc["meshes"]) == 1
    entries = {n["path"]: material for n, material, *_ in snap.visible()}
    colors = {
        "Block/Plain": [0.9, 0.1, 0.1],
        "Green": [0.1, 0.8, 0.1],
        "Blue": [0.1, 0.1, 0.7],
        "Custom": [0.64, 0.67, 0.71],
    }
    for key, color in colors.items():
        if key != "Custom":
            np.testing.assert_allclose(entries[key]["rgba"][:3], color, atol=1e-6)
    assert entries["Custom"]["material_type"] == "ShaderMaterial"
    assert "rgba" not in entries["Custom"]
    base = snap.doc["meshes"]["0"]["surfaces"][0]
    assert base["rgba"][0] > 0.8
    # Test that a surface override drops an unrelated inherited texture.
    base["texture"] = "res://old.png"
    assert "texture" not in next(
        m for n, m, *_ in snap.visible() if n["path"] == "Blue"
    )
    del base["texture"]
    out = tmp_path / "model"
    parts, report = convert(snap)
    export(parts, out, report)
    initial = model_digests(out)
    build(snap, project, out, None)
    result = json.loads((out / "appearance.json").read_text())
    assert result["triangles"] == 48 and len(result["groups"]) == 4
    assert list(result["shader_fallbacks"].values()) == [["Custom"]]
    assert model_digests(out) == initial
    m = mujoco.MjModel.from_xml_path(str(out / "with_visuals.xml"))
    stage = Usd.Stage.Open(str(out / "with_visuals.usda"))
    assert sum(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in stage.Traverse()) == 1
    assert (
        np.count_nonzero(m.geom_contype) > 0
        and np.count_nonzero(m.geom_conaffinity) == 1
    )
    for item in result["groups"]:
        name = item["group"]
        color = colors[item["nodes"][0]]
        np.testing.assert_allclose(m.mat(name).rgba[:3], color, atol=1e-6)
        usd = UsdGeom.Mesh.Get(stage, "/World/Visuals/" + name)
        expected = np.array(color)
        if item["nodes"][0] != "Custom":
            # Independent sRGB transfer curve. A fallback shader color stays
            # unchanged. Only BaseMaterial3D declares a source_color factor.
            expected = np.where(
                expected <= 0.04045,
                expected / 12.92,
                ((expected + 0.055) / 1.055) ** 2.4,
            )
        np.testing.assert_allclose(
            usd.GetDisplayColorAttr().Get()[0], expected, atol=1e-6
        )
        np.testing.assert_allclose(item["usd_rgba"][:3], expected, atol=1e-6)


def test_embedded_texture_captured_only_on_request(tmp_path):
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    project = root / "tests/fixture"
    hashes = []
    for choice in ("geometry", "textures"):
        source = tmp_path / choice
        subprocess.run(
            [
                root / "scripts/snapshot.sh",
                project,
                "res://materials.tscn",
                source,
                "0",
                choice,
            ],
            check=True,
            timeout=60,
        )
        snap = Snapshot(source)
        parts, report = convert(snap)
        out = source / "model"
        export(parts, out, report)
        hashes.append(model_digests(out))
        if choice == "geometry":
            assert not list(source.glob("albedo_*.png"))
            assert not snap.doc.get("embedded_albedos")
            continue
        assert len(snap.doc["embedded_albedos"]) == 1
        build(snap, project, out, None)
        log = json.loads((out / "appearance.json").read_text())
        assert len(log["embedded_albedos"]) == 1 and not log["missing_textures"]
        plain = next(g for g in log["groups"] if "Block/Plain" in g["nodes"])
        with Image.open(out / plain["file"]) as im:
            assert im.size == (2, 2)
            assert im.convert("RGBA").getpixel((1, 0)) == (180, 180, 180, 255)
        assert all(
            not g["file"] for g in log["groups"] if "Block/Plain" not in g["nodes"]
        )
        assert mujoco.MjModel.from_xml_path(str(out / "with_visuals.xml")).ntex == 1
    assert hashes[0] == hashes[1]
