"""Add an optional static albedo/UV layer to a previously validated physics scene."""

import argparse
import copy
import hashlib
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from .convert import fmt
from .scene import Snapshot, write_json


def batches(snap, bounds, shader_materials=None, overlays=None, *, isolated=()):
    groups = defaultdict(list)
    for node, part, v, f in snap.visible(bounds, overlays=overlays):
        if (
            shader_materials is not None
            and part.get("material_type") == "ShaderMaterial"
        ):
            key = part.get("shader") or part.get("material") or "(embedded)"
            shader_materials[key].append(node["path"])
        ids, remap = np.unique(f, return_inverse=True)
        uv = (
            part["uv2"][ids].copy()
            if "uv2" in part
            else snap.read(part["uv"], 2)[ids].copy()
            if "uv" in part
            else np.zeros((len(ids), 2))
        )
        # USD st and OBJ texture v increase up.
        uv[:, 1] = 1.0 - uv[:, 1]
        rgba = tuple(part.get("rgba", [0.64, 0.67, 0.71, 1.0]))
        key = part.get("texture", ""), rgba, tuple(part.get("linear_rgba", rgba))
        groups[key, node["path"] in isolated].append(
            (node["path"], v[ids], remap.reshape(-1, 3), uv)
        )
    for (k, _), pieces in groups.items():
        parts = []
        offset = 0
        for _, v, f, uv in pieces:
            parts.append(f + offset)
            offset += len(v)
        yield (
            k,
            np.vstack([p[1] for p in pieces]),
            np.vstack(parts),
            np.vstack([p[3] for p in pieces]),
            [p[0] for p in pieces],
        )


def add_usd(st, key, v, f, uv, col, tex, baked=None):
    obj = UsdGeom.Mesh.Define(st, "/World/Visuals/" + key)
    obj.CreateSubdivisionSchemeAttr("none")
    obj.CreateDoubleSidedAttr(True)
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, np.float32)))
    obj.CreateFaceVertexCountsAttr([3] * len(f))
    obj.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(), np.int32))
    )
    obj.CreateDisplayColorAttr([Gf.Vec3f(*col[:3])])
    attr = UsdGeom.PrimvarsAPI(obj).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    attr.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype=np.float32)))
    prefix = "/World/Looks/" + key
    mat = UsdShade.Material.Define(st, prefix)
    shader = UsdShade.Shader.Define(st, prefix + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if tex:
        reader = UsdShade.Shader.Define(st, prefix + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        texture = UsdShade.Shader.Define(st, prefix + "/BaseColor")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath("./" + tex)
        )
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        for axis in ("wrapS", "wrapT"):
            texture.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*col))
        color.ConnectToSource(texture.ConnectableAPI(), "rgb")
        if baked:
            if baked["alpha"]:
                shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
                    texture.ConnectableAPI(), "a"
                )
                if "threshold" in baked:
                    shader.CreateInput(
                        "opacityThreshold", Sdf.ValueTypeNames.Float
                    ).Set(float(baked["threshold"]))
            for name, channel, inputs in [
                (
                    "ORM",
                    "orm",
                    [("occlusion", "r"), ("roughness", "g"), ("metallic", "b")],
                ),
                ("Emission", "emission", [("emissiveColor", "rgb")]),
            ]:
                if channel not in baked["files"]:
                    continue
                sampler = UsdShade.Shader.Define(st, prefix + "/" + name)
                sampler.CreateIdAttr("UsdUVTexture")
                sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                    Sdf.AssetPath("./" + baked["files"][channel])
                )
                sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                    reader.ConnectableAPI(), "result"
                )
                sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(
                    "raw"
                )
                for field, component in inputs:
                    kind = (
                        Sdf.ValueTypeNames.Color3f
                        if component == "rgb"
                        else Sdf.ValueTypeNames.Float
                    )
                    shader.CreateInput(field, kind).ConnectToSource(
                        sampler.ConnectableAPI(), component
                    )
    else:
        color.Set(Gf.Vec3f(*col[:3]))
    UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)


def objfile(path, v, f, uv):
    with path.open("w") as fh:
        np.savetxt(fh, v, fmt="v %.9g %.9g %.9g")
        np.savetxt(fh, uv, fmt="vt %.8g %.8g")
        np.savetxt(fh, np.repeat(f + 1, 2, axis=1), fmt="f %i/%i %i/%i %i/%i")


def static_art(snap, frozen=()):
    """Filter art on a render-only snapshot, preserving standalone trigger visuals."""
    moving = {
        "CharacterBody3D",
        "RigidBody3D",
        "AnimatableBody3D",
        "VehicleBody3D",
        "PhysicalBone3D",
        "SoftBody3D",
    }
    bodies = {
        node["path"]: node["type"]
        for node in snap.doc.get("nodes", [])
        if node["type"] in moving or node["type"] == "StaticBody3D"
    }
    keep = []
    skipped = []
    for n in snap.doc["visuals"]:
        owner = n.get("grid", n["path"])
        if "#" in owner and owner.rpartition("#")[2].isdigit():
            owner = owner.rpartition("#")[0]
        while owner != "." and owner not in bodies:
            owner = owner.rpartition("/")[0] or "."
        if bodies.get(owner) in moving and bodies.get(owner) not in frozen:
            skipped.append(dict(path=n["path"], owner=owner, body=bodies[owner]))
        else:
            keep.append(n)
    filtered = copy.copy(snap)
    filtered.doc = dict(snap.doc, visuals=keep)
    return filtered, skipped


def build(
    snap,
    project,
    out,
    bounds,
    *,
    bake_size=None,
    static_visuals=False,
    target_area=None,
):
    from .appearance_audit import presentation_check

    project = Path(project).resolve()
    out = Path(out).resolve()
    assets = out / "appearance"
    assets.mkdir(exist_ok=True)
    isolated = set()
    if target_area:
        from .areas import area_index

        for area in area_index(snap, volumes=False)["areas"]:
            if area["path"] == target_area and area["role"] == "trigger_only":
                isolated.update(area["visuals"])
    omitted = []
    if static_visuals:
        import json

        from .convert import FREEZE_OPTIONS

        report = json.loads((out / "report.json").read_text())
        snap, omitted = static_art(
            snap, FREEZE_OPTIONS.get(report.get("freeze_bodies"), ())
        )
    baked = {}
    overlays = {}
    if bake_size is not None:
        from .bake import bake_materials

        overlays, bake_report = bake_materials(snap, project, out, bounds, bake_size)
        baked = bake_report["materials"]
        for item in baked.values():
            stem = "bake/" + item["key"]
            item["files"] = {"color": stem + "_color.png", "orm": stem + "_orm.png"}
            if item["emission"]:
                item["files"]["emission"] = stem + "_emission.exr"
    st = Usd.Stage.CreateNew(str(out / "visuals.usdc"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    UsdGeom.Xform.Define(st, "/World/Visuals")
    xml = ET.parse(out / "scene.xml").getroot()
    asset = xml.find("asset")
    world = xml.find("worldbody")
    for geom in world.findall("geom"):
        geom.set("rgba", "0 0 0 0")
    visual = ET.SubElement(xml, "visual")
    ET.SubElement(visual, "headlight", ambient=".48 .48 .48", diffuse=".8 .8 .8")
    log = []
    textures = {}
    needs = []
    shaders = defaultdict(list)
    embedded = snap.doc.get("embedded_albedos", {})
    for j, ((uri, col, linear_col), v, f, uv, paths) in enumerate(
        batches(snap, bounds, shaders, overlays, isolated=isolated)
    ):
        key = "surface_%03d" % j
        tex = None
        if uri in baked:
            item = baked[uri]
            tex = item["files"]["color"]
            token = item["key"]
            if uri not in textures:
                ET.SubElement(
                    asset,
                    "texture",
                    name=token,
                    type="2d",
                    file=tex,
                    nchannel="4" if item["alpha"] else "3",
                )
                textures[uri] = tex
        elif uri and (uri in embedded or uri.startswith("res://")):
            base_dir = snap.root.resolve() if uri in embedded else project
            source = (base_dir / embedded.get(uri, uri[6:])).resolve()
            if (
                base_dir in source.parents
                and source.is_file()
                and source.suffix.lower() in [".png", ".tga", ".jpg", ".jpeg", ".webp"]
            ):
                token = "a" + hashlib.sha256(uri.encode()).hexdigest()[:12]
                tex = f"appearance/{token}.png"
                if uri not in textures:
                    if source.suffix.lower() == ".png":
                        shutil.copyfile(source, out / tex)
                    else:
                        needs.append([str(source), str(out / tex)])
                    ET.SubElement(asset, "texture", name=token, type="2d", file=tex)
                    textures[uri] = tex
        add_usd(st, key, v, f, uv, linear_col, tex, baked.get(uri))
        row = dict(
            group=key,
            nodes=paths,
            triangles=len(f),
            texture=uri,
            file=tex,
            rgba=col,
            usd_rgba=linear_col,
        )
        if isolated and set(paths).issubset(isolated):
            row["target_area"] = target_area
        log.append(row)
        if uri in baked and "threshold" in baked[uri]:
            from shapely.errors import GEOSException

            from .cutout import clip

            try:
                v, f, uv = clip(v, f, uv, out / tex, baked[uri]["threshold"])
                row["mjcf_cutout"] = "opaque texel contours, simplified by 0.75 px"
            except (ValueError, GEOSException, np.linalg.LinAlgError) as exc:
                row["mjcf_cutout_fallback"] = str(exc)
        elif uri in baked and baked[uri]["alpha"]:
            row["mjcf_cutout_fallback"] = "Continuous opacity has no fixed cutoff."
        row["mjcf_triangles"] = len(f)
        if not len(f):
            continue
        objfile(assets / (key + ".obj"), v, f, uv)
        ET.SubElement(
            asset, "mesh", name=key, inertia="shell", file="appearance/" + key + ".obj"
        )
        mat = ET.SubElement(asset, "material", name=key, rgba=fmt(col))
        if tex:
            mat.set("texture", token)
        ET.SubElement(
            world,
            "geom",
            name=key,
            type="mesh",
            mesh=key,
            material=key,
            contype="0",
            conaffinity="0",
            group="2",
        )
    if needs:
        write_json(out / "texture-jobs.json", needs)
        base = Path(__file__).resolve().parents[1]
        subprocess.run(
            [
                str(base / "scripts/godot.sh"),
                "--path",
                str(base / "tests/fixture"),
                "--script",
                str(base / "grec/reencode.gd"),
                "--",
                str(out / "texture-jobs.json"),
            ],
            check=True,
            timeout=90,
        )
    st.GetRootLayer().Save()
    layer = Usd.Stage.CreateNew(str(out / "with_visuals.usda"))
    layer.GetRootLayer().subLayerPaths = ["./visuals.usdc", "./scene.usdc"]
    layer.SetDefaultPrim(layer.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(layer, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(layer, 1.0)
    UsdGeom.Imageable(layer.GetPrimAtPath("/World/Static")).MakeInvisible()
    layer.GetRootLayer().Save()
    ET.indent(xml)
    ET.ElementTree(xml).write(out / "with_visuals.xml", encoding="utf-8")
    report = dict(
        roi=bounds,
        static_visuals=static_visuals,
        omitted_visuals=omitted,
        triangles=sum(i["triangles"] for i in log),
        mjcf_triangles=sum(i["mjcf_triangles"] for i in log),
        mjcf_cutouts=sum("mjcf_cutout" in i for i in log),
        mjcf_cutout_fallbacks={
            i["group"]: i["mjcf_cutout_fallback"]
            for i in log
            if "mjcf_cutout_fallback" in i
        },
        textures=textures,
        embedded_albedos=sorted(set(textures).intersection(embedded)),
        groups=log,
        shader_fallbacks={key: sorted(set(paths)) for key, paths in shaders.items()},
        missing_textures=sorted(
            {row["texture"] for row in log if row["texture"] and not row["file"]}
        ),
    )
    if bake_size is not None:
        report["bake"] = bake_report
    write_json(out / "appearance.json", report)
    review = presentation_check(out)
    write_json(out / "appearance_audit.json", review)
    if not review["serialization_ok"]:
        raise ValueError("Presentation check failed. Inspect appearance_audit.json")
    print(
        "verified",
        len(log),
        "batches",
        report["triangles"],
        "triangles",
        len(textures),
        "textures",
        review["mjcf_colliders"],
        "MJCF colliders",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot")
    p.add_argument("project")
    p.add_argument("output")
    p.add_argument("--roi", type=float, nargs=6)
    p.add_argument("--bake-size", type=int)
    p.add_argument("--static-visuals", action="store_true")
    a = p.parse_args()
    build(
        Snapshot(a.snapshot),
        a.project,
        a.output,
        np.array(a.roi).reshape(2, 3) if a.roi else None,
        bake_size=a.bake_size,
        static_visuals=a.static_visuals,
    )
