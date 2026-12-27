"""Reopen the optional presentation layers and verify collision and material bindings."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from .verification import model_digests, visual_digests


def presentation_check(model):
    model = Path(model).resolve()
    base = mj.MjModel.from_xml_path(str(model / "scene.xml"))
    scene = mj.MjModel.from_xml_path(str(model / "with_visuals.xml"))
    meta = json.loads((model / "appearance.json").read_text())
    n = base.ngeom
    issues = []
    if (
        scene.nbody != base.nbody
        or scene.ngeom != n + sum(x["mjcf_triangles"] > 0 for x in meta["groups"])
        or np.any(scene.geom_contype[n:])
        or np.any(scene.geom_conaffinity[n:])
    ):
        issues.append("unexpected MJCF bodies, geoms or visual collisions")
    for name in (
        "bodyid",
        "type",
        "contype",
        "conaffinity",
        "size",
        "pos",
        "quat",
        "friction",
        "dataid",
    ):
        original = getattr(base, "geom_" + name)
        other = getattr(scene, "geom_" + name)[:n]
        if not np.array_equal(original, other):
            issues.append(f"MJCF collision {name} changed")
    for j in range(n):
        if base.geom(j).name != scene.geom(j).name:
            issues.append("MJCF collision name/order changed")
            break
    # OBJ asset IDs come after the collision meshes. Verify the compiled
    # collision vertices too, since IDs alone do not check mesh data.
    for name in ("mesh_vert", "mesh_face", "hfield_data", "hfield_size"):
        src = getattr(base, name)
        if not np.array_equal(src, getattr(scene, name)[: len(src)]):
            issues.append("MJCF collision buffer changed: " + name)
    stage = Usd.Stage.Open(str(model / "with_visuals.usda"))
    original = Usd.Stage.Open(str(model / "scene.usdc"))
    art = Usd.Stage.Open(str(model / "visuals.usdc"))

    def colliders(s):
        return {
            str(p.GetPath()) for p in s.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
        }

    static = colliders(original)
    if not static or colliders(stage) != static or colliders(art):
        issues.append("USD collision paths changed")
    if any(
        p.GetPath().HasPrefix("/World/Static") or p.HasAPI(UsdPhysics.RigidBodyAPI)
        for p in art.Traverse()
    ):
        issues.append("visual sublayer modifies physics")
    if list(stage.GetRootLayer().subLayerPaths) != ["./visuals.usdc", "./scene.usdc"]:
        issues.append("unexpected USD layer composition")
    for item in meta["groups"]:
        key = item["group"]
        mesh = UsdGeom.Mesh.Get(stage, "/World/Visuals/" + key)
        if not mesh or len(mesh.GetFaceVertexCountsAttr().Get()) != item["triangles"]:
            issues.append(key + " USD visual face count")
            continue
        prim = mesh.GetPrim()
        uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if not uv or len(uv.Get()) != len(mesh.GetPointsAttr().Get()):
            issues.append(key + " USD UV count")
        binding, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not binding or str(binding.GetPath()) != "/World/Looks/" + key:
            issues.append(key + " USD material binding")
        if "usd_rgba" in item:
            color = item["usd_rgba"]
            display = mesh.GetDisplayColorAttr().Get()
            if not display or not np.allclose(display[0], color[:3], rtol=0, atol=1e-6):
                issues.append(key + " USD display color")
            textured = bool(item["file"])
            path = "/World/Looks/" + key + ("/BaseColor" if textured else "/Shader")
            shade = UsdShade.Shader.Get(stage, path)
            inp = (
                shade.GetInput("scale" if textured else "diffuseColor")
                if shade
                else None
            )
            expected = color if textured else color[:3]
            if (
                not inp
                or inp.Get() is None
                or not np.allclose(inp.Get(), expected, rtol=0, atol=1e-6)
            ):
                issues.append(key + " USD linear tint")
        if item["mjcf_triangles"]:
            g = scene.geom(key)
            if (
                scene.mesh_facenum[g.dataid[0]] != item["mjcf_triangles"]
                or g.matid[0] < 0
            ):
                issues.append(key + " MJCF visual mesh or material")
        if item["file"]:
            source = UsdShade.Shader.Get(stage, "/World/Looks/" + key + "/BaseColor")
            if not source or not source.GetInput("file").Get().resolvedPath:
                issues.append(key + " unresolved USD texture")
            if item["mjcf_triangles"] and not np.any(
                scene.mat_texid[scene.geom(key).matid[0]] >= 0
            ):
                issues.append(key + " MJCF texture binding")
    return dict(
        serialization_ok=not issues,
        errors=issues,
        model_sha256=model_digests(model),
        visual_sha256=visual_digests(model),
        mjcf_colliders=n,
        usd_colliders=len(static),
        mjcf_triangles=meta["mjcf_triangles"],
        usd_triangles=meta["triangles"],
        scope="Static composition, collision buffers, visual face counts, bindings and file hashes. No image equivalence or dynamics claim.",
    )
