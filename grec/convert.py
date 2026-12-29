"""Static Godot snapshot -> shared collision records -> MJCF and USD Physics."""

import argparse
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from . import terrain
from .scene import Snapshot, pose, write_json
from .verification import USD_SOURCE_MODES, model_digests

# Static meshes already have an explicit surface, including any decomposition
# performed for MuJoCo. A second hull fit in a USD client can move that surface.
DEFAULT_MODE = "layered"
STATIC_MODES = (DEFAULT_MODE, "surface", "components", "hull", "coacd")
FREEZE_OPTIONS = {
    "animatable": ("AnimatableBody3D",),
    "rigid": ("RigidBody3D",),
    "both": ("AnimatableBody3D", "RigidBody3D"),
}
USD_MESH_MODES = {
    "triangles": "none",
    "source": "none",
    "auto": "none",
    "convex-hull": "convexHull",
}


def support_depth(value):
    return value if value in ("auto", "local") else float(value)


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


def hull(points, *, stats=None):
    points = np.unique(points, axis=0)
    h = ConvexHull(points)
    if stats is not None:
        stats["hull_volume_m3"] = float(h.volume)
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


def component_proxies(
    part,
    *,
    source_pose=None,
    warnings=None,
    layered=False,
    surface=False,
    support_depth_mm=None,
    align_front=False,
):
    """Split coplanar remnants into individual 4 mm prisms. Never hull a flat doorway."""
    if layered:
        grid = terrain.patch_tiles(part)
        if grid is not None:
            return grid
    if surface and not part.is_watertight:
        from .surfaces import panels

        winding = (
            -np.sign(np.linalg.det(source_pose[0])) if source_pose is not None else 1
        )
        return panels(
            part, depth=support_depth_mm, winding=winding, align_front=align_front
        )
    v = part.vertices
    # Very thin patches also become ill-conditioned at MuJoCo's mesh scale.
    if len(v) >= 4 and np.linalg.svd(v - v.mean(0), compute_uv=False)[-1] > 1e-5:
        stats = {"method": "component_hull"}
        proxy = hull(v, stats=stats)
        if part.is_watertight and part.is_winding_consistent:
            volume = float(abs(part.volume))
            if np.isclose(volume, stats["hull_volume_m3"], rtol=1e-5, atol=1e-10):
                return [proxy]
            reason = (
                "convex_fill"
                if volume < stats["hull_volume_m3"]
                else "inconsistent_volume"
            )
            stats.update(reason=reason, source_volume_m3=volume)
            if layered and source_pose is not None:
                from .orthogonal import imported_boxes

                try:
                    return imported_boxes(part, source_pose)
                except ValueError as exc:
                    stats["decomposition"] = str(exc)
                if reason == "convex_fill":
                    from .layered import decompose

                    try:
                        return decompose(part, source_pose)
                    except ValueError as exc:
                        stats["layered"] = str(exc)
        else:
            stats["reason"] = "open_or_inconsistent"
        if warnings is not None:
            warnings.append(stats)
        return [proxy]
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


def csg_solids(vertices, source_pose):
    """Never replace a subtraction or a cavity by an unverified hull."""
    from .layered import split_extrusions

    mesh = trimesh.Trimesh(
        vertices, np.arange(len(vertices)).reshape(-1, 3), process=True
    )
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("open or inconsistent CSG solid")
    components = mesh.split(only_watertight=False, repair=False)
    if not components or any(part.volume * mesh.volume <= 0 for part in components):
        raise ValueError("nested or inverted CSG components")
    result = []
    for part in components:
        warnings = []
        items = component_proxies(
            part, source_pose=source_pose, layered=True, warnings=warnings
        )
        if warnings:
            items = split_extrusions(part, source_pose)
        result.extend(items)
    return result


def proxies(c, snap, mode, *, warnings=None, support_depth_mm=None, align_front=False):
    a, t = pose(c)
    shape = c["kind"]
    if shape == "WorldBoundaryShape3D":
        from .boundary import plane

        return [plane(c)]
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
        if c.get("original") == "CSGShape3D" and mode in (
            "components",
            "layered",
            "surface",
        ):
            from .orthogonal import boxes_for_surface, boxes_from_planes

            if "box_size" in c:
                return proxies(
                    dict(c, kind="BoxShape3D", size=c["box_size"]), snap, mode
                )
            try:
                return boxes_for_surface(v)
            except ValueError:
                if not c.get("csg_class"):
                    raise
                try:
                    return csg_solids(v, (a, t))
                except ValueError as err:
                    try:
                        return boxes_from_planes(v)
                    except ValueError:
                        raise err from None
        if shape == "ConcavePolygonShape3D":
            try:
                grid = terrain.identify(v)
            except ValueError:
                if mode not in ("layered", "surface"):
                    raise
                grid = None  # Recheck each connected patch and its actual diagonal.
            if grid is not None:
                return [grid]
        if shape == "ConvexPolygonShape3D" or mode == "hull":
            if shape == "ConcavePolygonShape3D" and warnings is not None:
                warnings.append(dict(method="whole_hull", reason="unverified_fill"))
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
        pieces = []
        for part in parts:
            notes = []
            items = component_proxies(
                part,
                source_pose=(a, t),
                warnings=notes,
                layered=mode in ("layered", "surface"),
                surface=mode == "surface",
                support_depth_mm=support_depth_mm,
                align_front=align_front and c.get("backface_collision") is False,
            )
            if warnings is not None:
                warnings.extend(dict(piece=len(pieces), **row) for row in notes)
            pieces.extend(items)
        return pieces
    raise ValueError("unsupported " + shape)


def bounds(g):
    if g["kind"] == "plane":
        return np.array([[-np.inf] * 3, [np.inf] * 3])
    r = Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
    p = np.asarray(g["pos"])
    if g["kind"] == "hfield":
        x, y, z = g["size"]
        center = p + r @ [0.0, 0.0, (z - 0.1) / 2]
        extent = np.abs(r) @ [x / 2, y / 2, (z + 0.1) / 2]
        return np.array([center - extent, center + extent])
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


def approximation_counts(groups, mode):
    count = Counter()
    methods = {
        "components": "component_hull",
        "layered": "component_hull",
        "surface": "component_hull",
        "coacd": "coacd",
        "hull": "whole_hull",
    }
    for g in groups:
        if "approximation" in g:
            count[g["approximation"]] += 1
        elif g.get("source") == "ConcavePolygonShape3D" and g["kind"] == "mesh":
            count[methods.get(mode, "component_hull")] += 1
    return dict(count)


def convert(
    snap,
    roi=None,
    layer=1,
    mode=DEFAULT_MODE,
    *,
    support_depth_mm=None,
    align_front=False,
    freeze_bodies=None,
    repair_static=False,
    whole_grid_control=False,
    hollow_csg=False,
    invisible_walls=None,
    ignore_walls=(),
):
    from .walls import select

    if hollow_csg and not repair_static:
        raise ValueError("CSG skin requires static recovery")
    if repair_static and (
        mode != "surface" or roi is not None or freeze_bodies or not align_front
    ):
        raise ValueError(
            "Static recovery requires a full front-aligned surface selection"
        )
    recoveries = []
    if freeze_bodies is not None and freeze_bodies not in FREEZE_OPTIONS:
        raise ValueError("Unknown frozen body selection")
    frozen = FREEZE_OPTIONS.get(freeze_bodies, ())
    if align_front and mode != "surface":
        raise ValueError("Only surface mode supports front-aligned panels")
    if support_depth_mm in ("auto", "local"):
        if not align_front or roi is not None:
            raise ValueError(
                "Automatic backing requires front alignment and an uncropped surface export"
            )
    elif support_depth_mm is not None and (
        mode != "surface" or not np.isfinite(support_depth_mm) or support_depth_mm <= 0
    ):
        raise ValueError("A positive finite support depth requires surface mode")
    if mode not in STATIC_MODES:
        raise ValueError("Unknown static collision mode")
    snap, wall_info = select(snap, layer, invisible_walls, ignore_walls)
    ignored = {w["path"] for w in wall_info["ignored"]}
    groups = []
    issues = []
    skip = Counter()
    mesh_warnings = []
    decisions = []
    for i, c in enumerate(snap.doc["colliders"]):
        row = {
            "index": i,
            **{
                k: c[k]
                for k in (
                    "path",
                    "body",
                    "kind",
                    "original",
                    "layer",
                    "mask",
                    "cell",
                    "item",
                    "backface_collision",
                    "csg_class",
                )
                if k in c
            },
        }
        decisions.append(row)
        if c["path"] in ignored:
            row["status"] = "ignored_wall"
            skip["ignored_wall"] += 1
            continue
        selected = c["body"] == "StaticBody3D" or c["body"] in frozen
        if c["disabled"] or not selected or not (int(c["layer"]) & layer):
            reason = (
                "disabled" if c["disabled"] else c["body"] if not selected else "layer"
            )
            skip[reason] += 1
            row["status"] = reason
            continue
        if "points" in c and roi is not None:
            a, t = pose(c)
            v = snap.read(c["points"]) @ a.T + t
            if len(v) and not overlaps([v.min(0), v.max(0)], roi):
                skip["outside"] += 1
                row["status"] = "outside"
                continue
        notes = []
        try:
            pieces = proxies(
                c,
                snap,
                mode,
                warnings=notes,
                support_depth_mm=support_depth_mm,
                align_front=align_front,
            )
            if repair_static:
                from .enclosure import cause as shell_reason
                from .enclosure import recover_surface

                if (
                    hollow_csg
                    and c.get("original") == "CSGShape3D"
                    and "box_size" in c
                    and c.get("backface_collision") is False
                    and len(pieces) == 1
                    and pieces[0]["kind"] == "box"
                    and min(pieces[0]["size"]) > 0.56
                ):
                    from .enclosure import box_skin

                    pieces = box_skin(pieces[0])
                    recoveries.append(
                        dict(
                            index=i,
                            path=c["path"],
                            cause="agent_sized_interior",
                            method="hollow_csg",
                            status="proposed",
                            panels=len(pieces),
                            depth_mm=20,
                        )
                    )
                    reason = None
                else:
                    reason = shell_reason(c, pieces, notes)
                if reason:
                    replacement, trace = recover_surface(c, snap, support_depth_mm)
                    recoveries.append(
                        dict(index=i, path=c["path"], cause=reason, **trace)
                    )
                    if replacement:
                        pieces = replacement
                        notes.clear()
        except (ValueError, QhullError) as e:
            cause = str(e).splitlines()[0]
            if repair_static:
                from .repair import recover

                pieces, trace = recover(c, snap, layer, whole=whole_grid_control)
                if not pieces:
                    from .enclosure import recover_surface

                    if c["kind"] == "ConcavePolygonShape3D":
                        attempt = trace
                        pieces, trace = recover_surface(c, snap, support_depth_mm)
                        trace["first_attempt"] = attempt
                recoveries.append(dict(index=i, path=c["path"], cause=cause, **trace))
                notes.clear()
            else:
                pieces = []
            if not pieces:
                issues.append([c["path"], cause])
                row["status"] = "error"
                continue
        if not pieces:
            issues.append([c["path"], "empty decomposition"])
            row["status"] = "error"
            continue
        kept = {}
        for j, g in enumerate(pieces):
            if not overlaps(bounds(g), roi):
                continue
            g.update(
                id=f"g{i:05}_{j:03}",
                path=c["path"],
                source=c["kind"],
                layer=c["layer"],
                friction=c.get("friction", 0.8),
                material_source="override" if "friction" in c else "default",
            )
            kept[j] = g["id"]
            if c["body"] in frozen:
                g["frozen_from"] = c["body"]
                row["frozen"] = True
            groups.append(g)
        if not kept:
            skip["outside"] += 1
            row["status"] = "outside"
            continue
        row.update(status="exported", ids=list(kept.values()))
        if len(kept) != len(pieces):
            row["partial_selection"] = True
        for note in notes:
            piece = note.pop("piece", 0)
            if piece in kept:
                mesh_warnings.append(dict(path=c["path"], id=kept[piece], **note))
    extra = {"recoveries": recoveries} if repair_static else {}
    if support_depth_mm in ("auto", "local"):
        from .backing import choose_backing

        incomplete = (
            "incomplete_export"
            if issues or mesh_warnings or snap.doc.get("warnings")
            else None
        )
        extra["auto_support"] = choose_backing(groups, incomplete=incomplete)
        parts = {
            r["id"]: r["parts"]
            for r in extra["auto_support"]["decisions"]
            if "parts" in r
        }
        if parts:
            for row in decisions:
                if "ids" in row:
                    row["ids"] = [p for k in row["ids"] for p in parts.get(k, [k])]
    return groups, dict(
        source=snap.doc["source"],
        engine=snap.doc["engine"],
        roi=roi,
        layer=layer,
        mode=mode,
        visual_nodes=len(snap.doc["visuals"]),
        source_shapes=len(snap.doc["colliders"]),
        support_depth_mm=support_depth_mm,
        align_front=align_front,
        freeze_bodies=freeze_bodies,
        frozen_shapes=sum("frozen_from" in g for g in groups),
        source_types=dict(Counter(c["kind"] for c in snap.doc["colliders"])),
        exported_nodes=len(set(g["path"] for g in groups)),
        exported_shapes=len(groups),
        exported_types=dict(Counter(g["kind"] for g in groups)),
        skipped=dict(skip),
        issues=issues,
        approximations=approximation_counts(groups, mode),
        mesh_warnings=mesh_warnings,
        collision_decisions=decisions,
        invisible_walls=wall_info,
        extraction_warnings=snap.doc["warnings"],
        **extra,
    )


def fmt(v):
    return " ".join(f"{x:.12g}" for x in np.ravel(v))


def write_mjcf(gs, file):
    root = ET.Element("mujoco", model="grec")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep="0.002", gravity="0 0 -9.81")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    shared_tiles = {}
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
            vertex, face = fmt(g["vertices"]), fmt(g["faces"])
            name = g["id"]
            if g.get("approximation") == "bounded_grid":
                name = shared_tiles.setdefault((vertex, face), name)
            if name == g["id"]:
                ET.SubElement(assets, "mesh", name=name, vertex=vertex, face=face)
            args["mesh"] = name
        elif k == "plane":
            args["size"] = "0 0 0.1"
        elif k == "box":
            args["size"] = fmt(np.asarray(g["size"]) / 2.0)
        elif k == "sphere":
            args["size"] = fmt([g["radius"]])
        else:
            args["size"] = fmt([g["radius"], g["height"] / 2])
        ET.SubElement(world, "geom", **args)
    ET.indent(root)
    ET.ElementTree(root).write(file, encoding="utf-8")


def write_usd(gs, file, *, usd_mesh="triangles"):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    st = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    scene = UsdPhysics.Scene.Define(st, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr((0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(9.81)
    UsdGeom.Xform.Define(st, "/World/Static")
    mats = {}
    scopes = set()
    for g in gs:
        k = g["kind"]
        folder = "/World/Static"
        if "usd_scope" in g:
            from pxr import Sdf

            scope = g["usd_scope"]
            if not Sdf.Path.IsValidIdentifier(scope):
                raise ValueError("Invalid USD static scope")
            folder += "/" + scope
            if scope not in scopes:
                UsdGeom.Scope.Define(st, folder)
                scopes.add(scope)
        path = folder + "/" + g["id"]
        if k == "box":
            obj = UsdGeom.Cube.Define(st, path)
            obj.CreateSizeAttr(1.0)
        elif k == "plane":
            obj = UsdGeom.Plane.Define(st, path)
            obj.CreateAxisAttr("Z")
            obj.CreateWidthAttr(2.0)
            obj.CreateLengthAttr(2.0)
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
                USD_MESH_MODES[usd_mesh] if k == "mesh" else "none"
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
        # A float quaternion can round w to 1 while a small, nonzero
        # rotation remains in xyz. USD's matrix conversion then loses the yaw.
        obj.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Quatd(*map(float, g["quat"]))
        )
        if k == "box":
            obj.AddScaleOp().Set(Gf.Vec3f(*map(float, g["size"])))
        prim = obj.GetPrim()
        node_key = "grecSource" if g.get("external_source") else "godotNode"
        prim.SetCustomDataByKey(node_key, g["path"])
        if "frozen_from" in g:
            prim.SetCustomDataByKey("godotFrozenFrom", g["frozen_from"])
        if "source_index" in g:
            prim.SetCustomDataByKey("godotCollider", g["source_index"])
            prim.SetCustomDataByKey("godotBackfaceCollision", g["backface_collision"])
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


def export(gs, out, report, *, usd_mesh=None, source_snapshot=None, source_meshes=None):
    import mujoco as mj
    from pxr import Usd, UsdPhysics

    if usd_mesh is None:
        usd_mesh = report.get("usd_mesh", "triangles")
    if usd_mesh not in USD_MESH_MODES:
        raise ValueError("Unsupported USD mesh collision mode")
    report["usd_mesh"] = usd_mesh
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    sidecar = out / "usd_meshes.json"
    wall_file = out / "ignored_walls.json"
    ignored = report.get("invisible_walls", {}).get("ignored", [])
    if wall_file.exists():
        raise ValueError("Stale ignored_walls.json. Use a fresh destination.")
    if ignored:
        write_json(wall_file, ignored)
    if usd_mesh not in USD_SOURCE_MODES and (
        sidecar.exists() or source_meshes is not None
    ):
        raise ValueError("Unexpected USD source meshes. Use a fresh destination.")
    write_json(out / "shapes.json", gs)
    if not gs:
        write_json(out / "report.json", report)
        hint = "Check enabled static bodies, --layer and --roi."
        if ignored:
            hint += " Try --invisible-walls keep or inspect the missing ground."
        elif not report.get("source_shapes") and not report.get("visual_nodes"):
            hint = (
                "The captured tree has no geometry. For a trusted procedural level, "
                "use --project with --frames after checking when it finishes generating."
            )
        elif not report.get("source_shapes"):
            hint = (
                "The snapshot has visuals but no collision shapes. "
                "Select level geometry explicitly with --mode surface --collision-mesh NODE_PATH "
                "or try --mode single-floor for a limited proxy."
            )
        if (out / "mesh_candidates.json").is_file():
            hint += " Check model/mesh_candidates.json for eligible visual node paths and exclusions."
        raise ValueError("No collision geometry in selection. " + hint)
    xml = out / "scene.xml"
    usd = out / "scene.usdc"
    usd_shapes = gs
    if usd_mesh in USD_SOURCE_MODES:
        from .source_mesh import compose_usd, select_source_meshes

        if source_meshes is None:
            source_meshes = select_source_meshes(source_snapshot, gs, report)
        usd_shapes = compose_usd(gs, source_meshes, report)
        write_json(sidecar, source_meshes)
    write_mjcf(gs, xml)
    write_usd(usd_shapes, usd, usd_mesh=usd_mesh)
    m = mj.MjModel.from_xml_path(str(xml))
    st = Usd.Stage.Open(str(usd))
    n = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in st.Traverse())
    report.update(
        mjcf_reloaded=m.ngeom,
        usd_reloaded=n,
        sha256=model_digests(out),
    )
    write_json(out / "report.json", report)
    if m.ngeom != len(gs) or n != len(usd_shapes):
        raise ValueError("count mismatch")
    print(out, "MJCF:", m.ngeom, "USD:", n, "issues:", len(report.get("issues", [])))


def main():
    from .walls import add_options

    p = argparse.ArgumentParser()
    add_options(p)
    p.add_argument("snapshot")
    p.add_argument("out")
    p.add_argument(
        "--roi", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1")
    )
    p.add_argument("--layer", type=int, default=1)
    p.add_argument("--usd-mesh", choices=USD_MESH_MODES, default="triangles")
    p.add_argument("--support-depth-mm", type=support_depth)
    p.add_argument("--align-front", action="store_true")
    p.add_argument("--freeze-bodies", choices=FREEZE_OPTIONS)
    p.add_argument(
        "--mode",
        choices=STATIC_MODES,
        default=DEFAULT_MODE,
    )
    args = p.parse_args()
    roi = np.array(args.roi).reshape(2, 3) if args.roi else None
    if roi is not None and (roi[0] >= roi[1]).any():
        p.error("invalid bounds")
    snap = Snapshot(args.snapshot)
    gs, report = convert(
        snap,
        roi,
        args.layer,
        args.mode,
        support_depth_mm=args.support_depth_mm,
        align_front=args.align_front,
        freeze_bodies=args.freeze_bodies,
        invisible_walls=args.invisible_walls,
        ignore_walls=args.ignore_wall,
    )
    export(gs, args.out, report, usd_mesh=args.usd_mesh, source_snapshot=snap)


if __name__ == "__main__":
    main()
