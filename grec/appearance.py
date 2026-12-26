"""Add an optional static albedo/UV layer to a previously validated physics scene."""

import argparse, hashlib, shutil, subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt
from .scene import Snapshot, write_json
from .convert import fmt


def batches(snap, bounds):
    groups = defaultdict(list)
    for node, part, v, f in snap.visible(bounds):
        ids, remap = np.unique(f, return_inverse=True)
        uv = (
            snap.read(part["uv"], 2)[ids].copy()
            if "uv" in part
            else np.zeros((len(ids), 2))
        )
        # USD st and OBJ texture v increase up.
        uv[:, 1] = 1.0 - uv[:, 1]
        key = part.get("texture", ""), tuple(part.get("rgba", [0.64, 0.67, 0.71, 1.0]))
        groups[key].append((node["path"], v[ids], remap.reshape(-1, 3), uv))
    for k, pieces in groups.items():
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


def add_usd(st, key, v, f, uv, col, tex):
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
    else:
        color.Set(Gf.Vec3f(*col[:3]))
    UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)


def objfile(path, v, f, uv):
    with path.open("w") as fh:
        np.savetxt(fh, v, fmt="v %.9g %.9g %.9g")
        np.savetxt(fh, uv, fmt="vt %.8g %.8g")
        np.savetxt(fh, np.repeat(f + 1, 2, axis=1), fmt="f %i/%i %i/%i %i/%i")


def build(snap, project, out, bounds):
    import mujoco as mj

    project = Path(project).resolve()
    out = Path(out).resolve()
    assets = out / "appearance"
    assets.mkdir(exist_ok=True)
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
    for j, ((uri, col), v, f, uv, paths) in enumerate(batches(snap, bounds)):
        key = "surface_%03d" % j
        tex = None
        if uri.startswith("res://"):
            source = (project / uri[6:]).resolve()
            if (
                project in source.parents
                and source.is_file()
                and source.suffix.lower() in [".png", ".tga", ".jpg", ".jpeg"]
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
        add_usd(st, key, v, f, uv, col, tex)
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
        log.append(
            dict(group=key, nodes=paths, triangles=len(f), texture=uri, file=tex)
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
        triangles=sum(i["triangles"] for i in log),
        textures=textures,
        groups=log,
    )
    write_json(out / "appearance.json", report)
    m = mj.MjModel.from_xml_path(str(out / "with_visuals.xml"))
    print(
        "verified",
        len(log),
        "batches",
        report["triangles"],
        "triangles",
        len(textures),
        "textures",
        m.ngeom,
        "total geoms",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot")
    p.add_argument("project")
    p.add_argument("output")
    p.add_argument("--roi", type=float, nargs=6)
    a = p.parse_args()
    build(
        Snapshot(a.snapshot),
        a.project,
        a.output,
        np.array(a.roi).reshape(2, 3) if a.roi else None,
    )
