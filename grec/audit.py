"""Re-open generated assets and compare transforms, shape data, provenance and friction.

This is a serialization test, not a PhysX simulation or a navigability guarantee.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .convert import USD_MESH_MODES
from .scene import write_json
from .verification import USD_SOURCE_MODES, check_wall_manifest, model_digests


def vertex_residual(x, y):
    if x.shape != y.shape:
        raise ValueError("vertex count mismatch")
    if np.allclose(x, y, rtol=0, atol=1e-5):
        return float(np.max(abs(x - y)))
    return max(float(cKDTree(x).query(y)[0].max()), float(cKDTree(y).query(x)[0].max()))


def _pose(asset):
    return np.asarray(asset["pos"]), Rotation.from_quat(
        np.roll(asset["quat"], -1)
    ).as_matrix()


def _axes(kind, matrix, expected):
    # A cylinder/capsule's twist around its own axis has no physical effect.
    axes = {"sphere": [], "cylinder": [2], "capsule": [2]}.get(kind, [0, 1, 2])
    if not np.allclose(matrix[:, axes], expected[:, axes], atol=2e-6, rtol=0):
        raise ValueError("collision axes mismatch")


def check_mjcf(asset, model, d):
    kind = asset["kind"]
    g = model.geom(asset["id"])
    i = g.id
    if not (g.contype[0] or g.conaffinity[0]):
        raise ValueError("disabled MuJoCo collider")
    if g.type[0] != getattr(mj.mjtGeom, "mjGEOM_" + kind.upper()):
        raise ValueError("MJCF type mismatch")
    if not np.isclose(g.friction[0], asset["friction"], atol=1e-5, rtol=0):
        raise ValueError("friction mismatch")
    center, r = _pose(asset)
    rot = d.geom_xmat[i].reshape(3, 3)
    loc = d.geom_xpos[i]
    if kind == "mesh":
        mid = int(g.dataid[0])
        adr = model.mesh_vertadr[mid]
        local = model.mesh_vert[adr : adr + model.mesh_vertnum[mid]].astype(float)
        expected = np.array(asset["vertices"]) @ r.T + center
        return vertex_residual(expected, local @ rot.T + loc)
    _axes(kind, rot, r)
    mj_err = float(np.max(abs(loc - center)))
    if kind == "hfield":
        hi = int(g.dataid[0])
        start = model.hfield_adr[hi]
        z = np.array(asset["grid"])
        ny, nx = z.shape
        if (ny, nx) != (model.hfield_nrow[hi], model.hfield_ncol[hi]):
            raise ValueError("grid resolution mismatch")
        height = (
            model.hfield_data[start : start + nx * ny].astype(float).reshape(ny, nx)
            * model.hfield_size[hi, 2]
        )
        size = np.array(asset["size"])
        mj_err = max(
            mj_err,
            float(np.max(abs(height - z))),
            float(np.max(abs(model.hfield_size[hi, :2] * 2 - size[:2]))),
        )
        return mj_err
    if kind == "plane":
        return mj_err
    if kind == "box":
        expected, actual = asset["size"], g.size * 2
    else:
        expected, actual = [asset["radius"]], [g.size[0]]
        if kind != "sphere":
            expected.append(asset["height"])
            actual.append(g.size[1] * 2)
    return max(mj_err, float(np.max(abs(np.subtract(expected, actual)))))


def check_usd(asset, stage, transforms, usd_mesh):
    kind = asset["kind"]
    key = asset["id"]
    folder = "/World/Static/"
    if "usd_scope" in asset:
        folder += asset["usd_scope"] + "/"
    p = stage.GetPrimAtPath(folder + key)
    if (
        not p
        or not p.HasAPI(UsdPhysics.CollisionAPI)
        or not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
    ):
        raise ValueError("missing or disabled USD collider")
    node_key = "grecSource" if asset.get("external_source") else "godotNode"
    if p.GetCustomDataByKey(node_key) != asset["path"]:
        raise ValueError("source node mismatch")
    if p.GetCustomDataByKey("godotFrozenFrom") != asset.get("frozen_from"):
        raise ValueError("frozen body mismatch")
    if "source_index" in asset and (
        p.GetCustomDataByKey("godotCollider") != asset["source_index"]
        or p.GetCustomDataByKey("godotBackfaceCollision") != asset["backface_collision"]
    ):
        raise ValueError("source side or collider index mismatch")
    usd_type = {
        "box": "Cube",
        "plane": "Plane",
        "mesh": "Mesh",
        "hfield": "Mesh",
        "sphere": "Sphere",
        "capsule": "Capsule",
        "cylinder": "Cylinder",
    }[kind]
    if p.GetTypeName() != usd_type:
        raise ValueError("USD type mismatch")
    mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")
    if not mat:
        raise ValueError("no physics material")
    props = UsdPhysics.MaterialAPI(mat.GetPrim())
    if not np.allclose(
        [props.GetStaticFrictionAttr().Get(), props.GetDynamicFrictionAttr().Get()],
        asset["friction"],
        atol=1e-5,
        rtol=0,
    ):
        raise ValueError("friction mismatch")
    tm = np.asarray(transforms.GetLocalToWorldTransform(p)).T
    center, r = _pose(asset)
    if kind == "mesh":
        expected = np.asarray(asset["vertices"]) @ r.T + center
        mesh = UsdGeom.Mesh(p)
        other = np.asarray(mesh.GetPointsAttr().Get()) @ tm[:3, :3].T + tm[:3, 3]
        if not p.HasAPI(UsdPhysics.MeshCollisionAPI) or (
            UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()
            != USD_MESH_MODES[usd_mesh]
        ):
            raise ValueError("USD mesh collision approximation mismatch")
        # With triangle collision the face indices refer to specific points.
        # An unordered point-cloud comparison would miss changed connectivity.
        faces = np.asarray(asset["faces"])
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if (
            mesh.GetOrientationAttr().Get() != UsdGeom.Tokens.rightHanded
            or mesh.GetSubdivisionSchemeAttr().Get() != UsdGeom.Tokens.none
            or len(mesh.GetHoleIndicesAttr().Get() or [])
            or counts.shape != (len(faces),)
            or not np.all(counts == 3)
            or not np.array_equal(mesh.GetFaceVertexIndicesAttr().Get(), faces.ravel())
            or other.shape != expected.shape
        ):
            raise ValueError("USD mesh topology mismatch")
        return float(np.max(np.abs(expected - other)))
    scale = np.linalg.norm(tm[:3, :3], axis=0)
    if kind != "box" and not np.allclose(scale, 1.0, atol=2e-6, rtol=0):
        raise ValueError("unexpected USD scale")
    _axes(kind, tm[:3, :3] / scale, r)
    usd_err = float(np.max(abs(tm[:3, 3] - center)))
    if kind == "hfield":
        z = np.array(asset["grid"])
        ny, nx = z.shape
        size = np.array(asset["size"])
        mesh = UsdGeom.Mesh(p)
        if (
            not p.HasAPI(UsdPhysics.MeshCollisionAPI)
            or UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() != "none"
        ):
            raise ValueError("terrain requires triangles")
        pts = np.asarray(mesh.GetPointsAttr().Get()).reshape(ny, nx, 3)
        usd_err = max(
            usd_err,
            float(np.max(abs(pts[:, :, 2] - z))),
            float(np.max(abs(pts[:, :, 0] - np.linspace(-0.5, 0.5, nx) * size[0]))),
            float(
                np.max(
                    abs(pts[:, :, 1] - np.linspace(-0.5, 0.5, ny)[:, None] * size[1])
                )
            ),
        )
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        ll = np.arange(nx * ny).reshape(ny, nx)[:-1, :-1].ravel()
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if (
            mesh.GetOrientationAttr().Get() != UsdGeom.Tokens.rightHanded
            or mesh.GetSubdivisionSchemeAttr().Get() != UsdGeom.Tokens.none
            or len(mesh.GetHoleIndicesAttr().Get() or [])
            or counts.shape != (len(ll) * 2,)
            or not np.all(counts == 3)
        ):
            raise ValueError("terrain topology mismatch")
        if len(indices) != len(ll) * 2 or any(
            not np.array_equal(indices[s : s + len(ll), c], ll + k)
            for s, pattern in [(0, (0, 1, nx + 1)), (len(ll), (0, nx + 1, nx))]
            for c, k in enumerate(pattern)
        ):
            raise ValueError("terrain topology mismatch")
        return usd_err
    if kind == "plane":
        if p.GetAttribute("axis").Get() != "Z":
            raise ValueError("wrong plane orientation")
        return usd_err
    if kind == "box":
        expected = asset["size"]
        actual = scale * UsdGeom.Cube(p).GetSizeAttr().Get()
    else:
        expected, actual = [asset["radius"]], [p.GetAttribute("radius").Get()]
        if kind != "sphere":
            if p.GetAttribute("axis").Get() != "Z":
                raise ValueError("wrong axial setting")
            expected.append(asset["height"])
            actual.append(p.GetAttribute("height").Get())
    return max(usd_err, float(np.max(abs(np.subtract(expected, actual)))))


def audit(path, *, tolerance_m=0.0005):
    path = Path(path)
    report = json.loads((path / "report.json").read_text())
    # Old static mesh reports predate the setting and always used convexHull.
    usd_mesh = report.get("usd_mesh", "convex-hull")
    assets = json.loads((path / "shapes.json").read_text())
    problems = []
    if usd_mesh not in USD_MESH_MODES:
        problems.append(["report", "unknown USD mesh collision mode"])
    digests = model_digests(path)
    try:
        check_wall_manifest(path, report)
    except ValueError as error:
        problems.append(["ignored_walls.json", str(error)])
    for name, value in digests.items():
        if name == "shapes.json" and name not in report["sha256"]:
            continue
        if value != report["sha256"].get(name):
            problems.append([name, "checksum mismatch"])
    m = mj.MjModel.from_xml_path(str(path / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    stage = Usd.Stage.Open(str(path / "scene.usdc"))
    if (
        UsdGeom.GetStageUpAxis(stage) != "Z"
        or abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-9
    ):
        problems.append(["world", "units/axis mismatch"])
    transforms = UsdGeom.XformCache()
    count = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse())
    usd_assets = assets
    if usd_mesh in USD_SOURCE_MODES:
        from .source_mesh import compose_usd

        try:
            meshes = json.loads((path / "usd_meshes.json").read_text())
            usd_assets = compose_usd(assets, meshes, report)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            problems.append(["usd_meshes.json", str(exc).splitlines()[0]])
            usd_assets = []
    elif "usd_meshes.json" in digests or "usd_meshes.json" in report["sha256"]:
        problems.append(["usd_meshes.json", "unexpected source mapping"])
    if (
        len(assets) != m.ngeom
        or len(usd_assets) != count
        or any(
            len({g["id"] for g in group}) != len(group)
            for group in (assets, usd_assets)
        )
    ):
        problems.append(["world", "count/id mismatch"])
    maxima = np.zeros(2)
    for side, (group, check, args) in enumerate(
        [
            (assets, check_mjcf, (m, d)),
            (usd_assets, check_usd, (stage, transforms, usd_mesh)),
        ]
    ):
        for a in group:
            try:
                error = check(a, *args)
                if not np.isfinite(error) or error > tolerance_m:
                    raise ValueError("geometry residual " + str(error))
                maxima[side] = max(maxima[side], error)
            except (ValueError, TypeError, KeyError, RuntimeError, IndexError) as exc:
                problems.append([a["id"], str(exc).splitlines()[0]])
    return dict(
        serialization_ok=not problems,
        model_sha256=digests,
        n=len(assets),
        mjcf=m.ngeom,
        usd=count,
        usd_mesh=usd_mesh,
        max_checked_error_mm={"mjcf": maxima[0] * 1000, "usd": maxima[1] * 1000},
        tolerance_mm=tolerance_m * 1000,
        errors=problems,
        conversion_issues=report.get("issues", []),
        mesh_warning_count=len(report.get("mesh_warnings", [])),
        warnings=report.get("extraction_warnings", []),
        heightfields=sum(g["kind"] == "hfield" for g in assets),
        scope="Authored 3D transforms, collision dimensions or vertices, source and friction. No solver contact tests.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    args = p.parse_args()
    info = audit(args.model)
    write_json(args.model / "audit.json", info)
    print(
        args.model,
        info["serialization_ok"],
        info["n"],
        info["max_checked_error_mm"],
        info["errors"][:2],
    )
    raise SystemExit(0 if info["serialization_ok"] else 1)
