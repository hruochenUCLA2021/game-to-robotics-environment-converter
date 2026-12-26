"""Static Godot snapshot -> shared collision records -> MJCF and USD Physics."""

from pathlib import Path
from collections import Counter
import argparse, hashlib
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
import trimesh
from . import terrain
from .scene import Snapshot, pose, write_json


def frame(a, t):
    s = np.linalg.norm(a, axis=0)
    if np.any(s < 1e-8):
        raise ValueError("singular transform")
    rot = a / s
    if not np.allclose(rot.T @ rot, np.eye(3), atol=2e-5):
        raise ValueError("sheared transform requires a convex proxy")
    if np.linalg.det(rot) < 0:
        rot[:, 0] *= -1
    return dict(pos=t, quat=np.roll(Rotation.from_matrix(rot).as_quat(), 1)), s


def box(center, size, basis=np.eye(3)):
    p, s = frame(basis, np.array(center))
    return dict(kind="box", size=s * np.asarray(size), **p)


def hull(points):
    points = np.unique(points, axis=0)
    h = ConvexHull(points)
    f = h.simplices.copy()
    tri = points[f]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    swap = (normals * h.equations[:, :3]).sum(1) < 0
    f[swap] = f[swap, ::-1]
    used, idx = np.unique(f, return_inverse=True)
    v = points[used]
    center = v.mean(0)
    return dict(
        kind="mesh",
        pos=center,
        quat=[1.0, 0.0, 0.0, 0.0],
        vertices=v - center,
        faces=idx.reshape(-1, 3),
    )


def component_proxies(part):
    """Split coplanar remnants into individual 4 mm prisms. Never hull a flat doorway."""
    v = part.vertices
    # Very thin patches also become ill-conditioned at MuJoCo's mesh scale.
    if len(v) >= 4 and np.linalg.svd(v - v.mean(0), compute_uv=False)[-1] > 1e-5:
        return [hull(v)]
    result = []
    for tri in part.triangles:
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        length = np.linalg.norm(n)
        if length < 1e-10:
            continue
        eps = 0.002 * n / length
        g = hull(np.vstack([tri + eps, tri - eps]))
        g["approximation"] = "thin_prism_4mm"
        result.append(g)
    if not result:
        raise ValueError("empty or degenerate patch")
    return result


def proxies(c, snap, mode):
    a, t = pose(c)
    shape = c["kind"]
    if shape == "BoxShape3D":
        try:
            return [box(t, c["size"], a)]
        except ValueError:
            return [hull(trimesh.creation.box(extents=c["size"]).vertices @ a.T + t)]
    if shape == "SphereShape3D":
        _, s = frame(a, t)
        if np.ptp(s) > 1e-5:
            raise ValueError("nonuniform sphere")
        return [
            dict(
                kind="sphere",
                pos=t,
                quat=[1.0, 0.0, 0.0, 0.0],
                radius=c["radius"] * s[0],
            )
        ]
    if shape in ("CylinderShape3D", "CapsuleShape3D"):
        # Godot primitive axes are Y. Both output formats use local Z.
        p, s = frame(a[:, [0, 2, 1]], t)
        if abs(s[0] - s[1]) > 1e-5:
            raise ValueError("elliptic primitive")
        radius = c["radius"] * s[0]
        length = c["height"] * s[2]
        if shape == "CapsuleShape3D":
            if np.ptp(s) > 1e-5:
                raise ValueError("nonuniform capsule")
            length -= 2 * radius
            if length < 1e-7:
                return [dict(kind="sphere", radius=radius, **p)]
        return [
            dict(
                kind="capsule" if shape == "CapsuleShape3D" else "cylinder",
                radius=radius,
                height=length,
                **p,
            )
        ]
    if shape == "HeightMapShape3D":
        h, w = int(c["depth"]), int(c["width"])
        x, z = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
        v = (
            np.column_stack([x.ravel(), snap.read(c["samples"], 1).ravel(), z.ravel()])
            @ a.T
            + t
        )
        xs, ix = np.unique(v[:, 0], return_inverse=True)
        ys, iy = np.unique(v[:, 1], return_inverse=True)
        if len(xs) * len(ys) != len(v):
            raise ValueError("non-axis-aligned grid")
        grid = np.full((len(ys), len(xs)), np.nan)
        grid[iy, ix] = v[:, 2]
        return [terrain.heightfield(xs, ys, grid)]
    if shape in ("ConvexPolygonShape3D", "ConcavePolygonShape3D"):
        v = snap.read(c["points"]) @ a.T + t
        if c.get("original") == "CSGShape3D" and mode == "components":
            from .orthogonal import boxes_for_surface

            # Never replace a failed boolean decomposition by an enclosing hull.
            return boxes_for_surface(v)
        if shape == "ConcavePolygonShape3D":
            grid = terrain.identify(v)
            if grid is not None:
                return [grid]
        if shape == "ConvexPolygonShape3D" or mode == "hull":
            return [hull(v)]
        m = trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=True)
        if mode == "coacd":
            import coacd

            coacd.set_log_level("error")
            chunks = coacd.run_coacd(
                coacd.Mesh(m.vertices, m.faces.astype("i4")),
                threshold=0.05,
                seed=1701,
                max_convex_hull=32,
            )
            return [hull(p) for p, _ in chunks]
        parts = m.split(only_watertight=False, repair=False)
        if not parts:
            raise ValueError("no components")
        return [g for p in parts for g in component_proxies(p)]
    raise ValueError("unsupported " + shape)


def bounds(g):
    r = Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
    p = np.asarray(g["pos"])
    if g["kind"] == "hfield":
        x, y, z = g["size"]
        return np.array([p - [x / 2, y / 2, 0.1], p + [x / 2, y / 2, z]])
    if g["kind"] == "mesh":
        v = np.asarray(g["vertices"]) @ r.T + p
        return np.array([v.min(0), v.max(0)])
    if g["kind"] == "box":
        half = np.abs(r) @ (np.asarray(g["size"]) / 2)
    elif g["kind"] == "sphere":
        half = np.full(3, g["radius"])
    else:
        axial = np.abs(r[:, 2])
        radial = (
            np.sqrt(np.maximum(0.0, 1 - axial**2)) if g["kind"] == "cylinder" else 1
        )
        half = axial * g["height"] / 2 + g["radius"] * radial
    return np.array([p - half, p + half])


def overlaps(b, roi):
    return roi is None or (np.all(b[1] >= roi[0]) and np.all(b[0] <= roi[1]))


def convert(snap, roi=None, layer=1, mode="components"):
    groups = []
    issues = []
    skip = Counter()
    for i, c in enumerate(snap.doc["colliders"]):
        if (
            c["disabled"]
            or c["body"] != "StaticBody3D"
            or not (int(c["layer"]) & layer)
        ):
            skip[
                "disabled"
                if c["disabled"]
                else c["body"]
                if c["body"] != "StaticBody3D"
                else "layer"
            ] += 1
            continue
        if "points" in c and roi is not None:
            a, t = pose(c)
            v = snap.read(c["points"]) @ a.T + t
            if len(v) and not overlaps([v.min(0), v.max(0)], roi):
                skip["outside"] += 1
                continue
        try:
            pieces = proxies(c, snap, mode)
        except (ValueError, QhullError) as e:
            issues.append([c["path"], str(e).splitlines()[0]])
            continue
        if not pieces:
            issues.append([c["path"], "empty decomposition"])
            continue
        kept = False
        for j, g in enumerate(pieces):
            if not overlaps(bounds(g), roi):
                continue
            kept = True
            g.update(
                id=f"g{i:05}_{j:03}",
                path=c["path"],
                source=c["kind"],
                layer=c["layer"],
                friction=c.get("friction", 0.8),
                material_source="override" if "friction" in c else "default",
            )
            groups.append(g)
        if not kept:
            skip["outside"] += 1
    return groups, dict(
        source=snap.doc["source"],
        engine=snap.doc["engine"],
        roi=roi,
        layer=layer,
        mode=mode,
        visual_nodes=len(snap.doc["visuals"]),
        source_shapes=len(snap.doc["colliders"]),
        source_types=dict(Counter(c["kind"] for c in snap.doc["colliders"])),
        exported_nodes=len(set(g["path"] for g in groups)),
        exported_shapes=len(groups),
        exported_types=dict(Counter(g["kind"] for g in groups)),
        skipped=dict(skip),
        issues=issues,
        approximations=dict(
            Counter(g["approximation"] for g in groups if "approximation" in g)
        ),
        extraction_warnings=snap.doc["warnings"],
    )


def fmt(v):
    return " ".join(f"{x:.12g}" for x in np.ravel(v))


def write_mjcf(gs, file):
    root = ET.Element("mujoco", model="grec")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep="0.002", gravity="0 0 -9.81")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    for g in gs:
        k = g["kind"]
        args = dict(
            type=k,
            name=g["id"],
            pos=fmt(g["pos"]),
            quat=fmt(g["quat"]),
            friction=fmt([g["friction"], 0.005, 0.0001]),
            group="0",
        )
        if k == "hfield":
            grid = np.asarray(g["grid"])
            ny, nx = grid.shape
            w, h, amp = g["size"]
            ET.SubElement(
                assets,
                "hfield",
                name=g["id"],
                nrow=str(ny),
                ncol=str(nx),
                elevation=fmt(np.where(abs(grid[::-1]) < 1e-10, 0.0, grid[::-1])),
                size=fmt([w / 2, h / 2, amp, 0.1]),
            )
            args["hfield"] = g["id"]
        elif k == "mesh":
            ET.SubElement(
                assets,
                "mesh",
                name=g["id"],
                vertex=fmt(g["vertices"]),
                face=fmt(g["faces"]),
            )
            args["mesh"] = g["id"]
        elif k == "box":
            args["size"] = fmt(np.asarray(g["size"]) / 2.0)
        elif k == "sphere":
            args["size"] = fmt([g["radius"]])
        else:
            args["size"] = fmt([g["radius"], g["height"] / 2])
        ET.SubElement(world, "geom", **args)
    ET.indent(root)
    ET.ElementTree(root).write(file, encoding="utf-8")


def write_usd(gs, file):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Vt

    st = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    scene = UsdPhysics.Scene.Define(st, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr((0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(9.81)
    UsdGeom.Xform.Define(st, "/World/Static")
    mats = {}
    for g in gs:
        k = g["kind"]
        path = "/World/Static/" + g["id"]
        if k == "box":
            obj = UsdGeom.Cube.Define(st, path)
            obj.CreateSizeAttr(1.0)
        elif k in ("mesh", "hfield"):
            if k == "hfield":
                v, f = terrain.mesh(g)
                g = dict(g, vertices=v, faces=f)
            obj = UsdGeom.Mesh.Define(st, path)
            obj.CreatePointsAttr(
                Vt.Vec3fArray.FromNumpy(
                    np.ascontiguousarray(g["vertices"], dtype=np.float32)
                )
            )
            obj.CreateFaceVertexCountsAttr([3] * len(g["faces"]))
            obj.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(np.asarray(g["faces"], dtype=np.int32).ravel())
            )
            obj.CreateSubdivisionSchemeAttr("none")
            UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr(
                "convexHull" if k == "mesh" else "none"
            )
        else:
            obj = {
                "cylinder": UsdGeom.Cylinder,
                "capsule": UsdGeom.Capsule,
                "sphere": UsdGeom.Sphere,
            }[k].Define(st, path)
            obj.CreateRadiusAttr(float(g["radius"]))
            if k != "sphere":
                obj.CreateHeightAttr(float(g["height"]))
                obj.CreateAxisAttr("Z")
        obj.AddTranslateOp().Set(Gf.Vec3d(*map(float, g["pos"])))
        obj.AddOrientOp().Set(Gf.Quatf(*map(float, g["quat"])))
        if k == "box":
            obj.AddScaleOp().Set(Gf.Vec3f(*map(float, g["size"])))
        prim = obj.GetPrim()
        prim.SetCustomDataByKey("godotNode", g["path"])
        UsdPhysics.CollisionAPI.Apply(prim)
        mu = float(g["friction"])
        if mu not in mats:
            mat = UsdShade.Material.Define(
                st, "/World/PhysicsMaterial_" + str(len(mats))
            )
            p = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            p.CreateStaticFrictionAttr(mu)
            p.CreateDynamicFrictionAttr(mu)
            p.CreateRestitutionAttr(0.0)
            mats[mu] = mat
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            mats[mu], materialPurpose="physics"
        )
    st.GetRootLayer().Save()


def export(gs, out, report):
    import mujoco as mj
    from pxr import Usd, UsdPhysics

    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    write_json(out / "shapes.json", gs)
    if not gs:
        write_json(out / "report.json", report)
        raise ValueError("No collision geometry in selection")
    xml = out / "scene.xml"
    usd = out / "scene.usdc"
    write_mjcf(gs, xml)
    write_usd(gs, usd)
    m = mj.MjModel.from_xml_path(str(xml))
    st = Usd.Stage.Open(str(usd))
    n = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in st.Traverse())
    report.update(
        mjcf_reloaded=m.ngeom,
        usd_reloaded=n,
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [xml, usd]},
    )
    write_json(out / "report.json", report)
    if m.ngeom != n or n != len(gs):
        raise ValueError("count mismatch")
    print(out, "shapes:", n, "issues:", len(report.get("issues", [])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshot")
    p.add_argument("out")
    p.add_argument(
        "--roi", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1")
    )
    p.add_argument("--layer", type=int, default=1)
    p.add_argument(
        "--mode", choices=["components", "hull", "coacd"], default="components"
    )
    args = p.parse_args()
    roi = np.array(args.roi).reshape(2, 3) if args.roi else None
    if roi is not None and (roi[0] >= roi[1]).any():
        p.error("invalid bounds")
    snap = Snapshot(args.snapshot)
    gs, report = convert(snap, roi, args.layer, args.mode)
    export(gs, args.out, report)


if __name__ == "__main__":
    main()
