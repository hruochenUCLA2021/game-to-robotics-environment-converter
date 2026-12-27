"""Texture calibration, seam safety, frozen art and optional GPU integration."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
from PIL import Image
from pxr import Usd, UsdShade

from grec import bake
from grec.__main__ import main
from grec.appearance_audit import presentation_check
from grec.cutout import clip_arrays
from grec.scene import Snapshot
from grec.verification import verified_input

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "tests/fixture"


def read(path):
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    d = tmp_path_factory.mktemp("baking")
    subprocess.run(
        [ROOT / "scripts/snapshot.sh", PROJECT, "res://bake.tscn", d],
        timeout=60,
        check=True,
    )
    return Snapshot(d)


def convert_chart(d, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grec",
            "--project",
            str(PROJECT),
            "--scene",
            "res://bake.tscn",
            "--out",
            str(d),
            "--static-visuals",
            "--bake-materials",
            "--bake-size",
            "256",
        ],
    )
    main()
    model = d / "model"
    assert verified_input(model, require_visuals=True)
    return model


def test_camera_only_overlay_does_not_touch_snapshot(source):
    jobs, originals = bake.jobs_for(source, None)
    assert len(jobs) == len(originals) == 6
    n, part = originals[0]
    v = source.read(part["v"])
    f = source.read(part["f"], 3, "<i4")
    before = source.buf
    overlay = {
        (n["path"], 0): dict(
            vertices=v, faces=f, uv=np.zeros((len(v), 2)), texture="baked://chart"
        )
    }
    original = list(source.visible())
    result = list(source.visible(overlays=overlay))
    assert result[0][1]["texture"] == "baked://chart"
    assert "texture" not in original[0][1]
    assert source.buf == before
    for a, b in zip(original, result):
        np.testing.assert_array_equal(a[2][a[3]], b[2][b[3]])
    region = np.array([[-0.5, -0.5, -1], [0.5, 0.5, 1]])
    cropped, _ = bake.jobs_for(source, region)
    assert len(cropped) == 1 and cropped[0]["node"] == "Chart"


def test_uv2_can_split_seams_but_cannot_modify_the_source(source):
    _, part = bake.jobs_for(source, None)[1][0]
    v = source.read(part["v"])
    f = source.read(part["f"], 3, "<i4")
    new = v[f[::-1]].reshape(-1, 3)
    idx = np.arange(len(new)).reshape(-1, 3)
    bake.check_topology(source, part, new, idx[:, [1, 2, 0]])
    for points, faces in [
        (new, idx[::-1, ::-1]),
        (new, idx[:1]),
        (new + 1e-4, idx),
        (new, idx + 1),
    ]:
        with pytest.raises(ValueError, match="UV2"):
            bake.check_topology(source, part, points, faces)
    with pytest.raises(ValueError, match="identifier"):
        bake.read_bake(source.root, dict(key="../outside"), 256)


@pytest.mark.parametrize("problem", ["display", "timeout", "incomplete", "empty"])
def test_missing_gpu_is_explicit_and_never_changes_geometry(
    tmp_path, monkeypatch, problem
):
    def broken(project, folder):
        if problem == "display":
            raise ValueError("No display available")
        if problem == "timeout":
            raise subprocess.TimeoutExpired("godot", 30)
        if problem == "empty":
            return
        (folder / "result.json").write_text("{}")

    monkeypatch.setattr(bake, "render", broken)
    model = convert_chart(tmp_path, monkeypatch)
    art = read(model / "appearance.json")
    assert art["bake"]["failure"] and art["bake"]["accepted"] == 0
    assert len(art["bake"]["fallbacks"]) == 5
    assert (
        len(art["omitted_visuals"]) == 1
        and art["omitted_visuals"][0]["owner"] == "Pilot"
    )
    assert art["triangles"] == art["mjcf_triangles"] == 10
    assert read(tmp_path / "run.json")["export_status"] == "verified"
    # Mutating a render asset blocks playback but not a physics-only run.
    path = next((model / "appearance").glob("*.obj"))
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Visual files"):
        verified_input(model, require_visuals=True)
    assert verified_input(model)


def test_empty_job_set_and_bad_resolution(tmp_path, monkeypatch):
    def unexpected(*a):
        raise AssertionError("No GPU call for an empty selection")

    monkeypatch.setattr(bake, "render", unexpected)
    snap = SimpleNamespace(visible=lambda bounds: [])
    assert bake.bake_materials(snap, PROJECT, tmp_path, None)[1]["attempted"] == 0
    for limit in (0, 63, 4097):
        with pytest.raises(ValueError, match="64"):
            bake.bake_materials(snap, PROJECT, tmp_path, None, limit)


@pytest.mark.parametrize("mirrored", [False, True])
def test_cutout_respects_threshold_holes_winding_and_repeated_uv(mirrored):
    alpha = np.full((12, 12), 255, np.uint8)
    alpha[:, :3] = 0
    alpha[3:6, 6:9] = 0
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    v = np.c_[uv, np.zeros(4)]
    if mirrored:
        v[:, 0] *= -1
    f = np.array([[0, 1, 2], [0, 2, 3]])
    xyz, faces, st = clip_arrays(
        np.vstack([v, v + [3, 0, 0]]),
        np.vstack([f, f + 4]),
        np.vstack([uv, uv]),
        alpha,
        0.5,
    )
    tri = xyz[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.all(cross[:, 2] * (-1 if mirrored else 1) > 0)
    assert abs(cross[:, 2].sum()) / 2 == pytest.approx(2 * (0.75 - 0.0625), abs=1e-6)
    assert np.all(st[:, 0] >= 0.25 - 1e-6)
    assert not len(clip_arrays(v, f, uv, np.zeros_like(alpha), 0.5)[1])
    with pytest.raises(ValueError, match="UV"):
        clip_arrays(v, f, uv * 0, alpha, 0.5)


def test_presentation_check_detects_enabled_visual_collisions(tmp_path, monkeypatch):
    import xml.etree.ElementTree as ET

    monkeypatch.setattr(bake, "render", lambda *args: None)
    model = convert_chart(tmp_path, monkeypatch)
    file = model / "with_visuals.xml"
    tree = ET.parse(file)
    extra = tree.find('.//worldbody/geom[@group="2"]')
    extra.attrib.pop("mesh")
    extra.attrib.update(contype="1", type="sphere", size=".1")
    tree.write(file)
    result = presentation_check(model)
    assert not result["serialization_ok"] and "collisions" in result["errors"][0]


@pytest.mark.skipif(
    os.environ.get("GREC_GPU_TESTS") != "1",
    reason="Opt in with GREC_GPU_TESTS=1 on a Godot Forward+ host",
)
def test_real_shader_bake_and_renderer(tmp_path, monkeypatch):
    model = convert_chart(tmp_path, monkeypatch)
    report = read(model / "appearance.json")
    info = report["bake"]
    assert (info["attempted"], info["accepted"], info["unique_jobs"]) == (5, 4, 4)
    assert (
        info["fallbacks"][0]["node"] == "Unsupported"
        and "time-dependent" in info["fallbacks"][0]["reason"]
    )
    assert report["mjcf_cutouts"] == 1 and not report["mjcf_cutout_fallbacks"]
    by_node = {n[0]: v for v in info["materials"].values() for n in v["instances"]}
    assert by_node["Chart"] == by_node["Reuse"]
    chart = by_node["Chart"]["files"]
    with Image.open(model / chart["color"]) as tex:
        assert tex.size == (256, 256)
        assert tex.getpixel((64, 192))[:3] == pytest.approx([137, 225, 137], abs=4)
    with Image.open(model / chart["orm"]) as tex:
        assert tex.getpixel((128, 128))[:3] == pytest.approx([178, 89, 153], abs=2)
    with Image.open(model / by_node["Gradient"]["files"]["color"]) as tex:
        r, g, b, _ = tex.getpixel((128, 128))
        assert g > r + 55 and g > b + 40
    with Image.open(model / by_node["Clip"]["files"]["color"]) as tex:
        assert tex.getpixel((64, 128))[3] == 0 and tex.getpixel((192, 128))[3] == 255
    stage = Usd.Stage.Open(str(model / "with_visuals.usda"))
    for row in report["groups"]:
        surface = UsdShade.Shader.Get(stage, "/World/Looks/" + row["group"] + "/Shader")
        if "Clip" in row["nodes"]:
            assert (
                surface.GetInput("opacityThreshold").Get() == 0.5
                and surface.GetInput("opacity").HasConnectedSource()
            )
        if "Chart" in row["nodes"]:
            for channel in ("emissiveColor", "metallic", "roughness", "occlusion"):
                assert surface.GetInput(channel).HasConnectedSource()
    scene = mj.MjModel.from_xml_path(str(model / "with_visuals.xml"))
    state = mj.MjData(scene)
    mj.mj_forward(scene, state)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth = 90.0
    cam.elevation = -89.99
    cam.distance = 3.0
    scene.vis.headlight.ambient[:] = 1
    scene.vis.headlight.diffuse[:] = 0
    scene.vis.headlight.specular[:] = 0
    with mj.Renderer(scene, height=256, width=256) as renderer:
        cam.lookat[:] = [0.0, 0.0, 0.0]
        renderer.update_scene(state, camera=cam)
        pixels = renderer.render()
        assert pixels[179, 77] == pytest.approx([64, 190, 64], abs=5)
        cam.lookat[:] = [3.0, 0.0, 0.0]
        renderer.update_scene(state, camera=cam)
        rgb = renderer.render()
        assert rgb[128, 77].max() < 5 and rgb[128, 179, 1] > 150
