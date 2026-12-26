"""Re-open generated assets and compare transforms, shape data, provenance and friction.

This is a serialization test, not a PhysX simulation or a navigability guarantee.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from .scene import write_json


def vertex_residual(x, y):
    if x.shape != y.shape:
        raise ValueError("vertex count mismatch")
    if np.allclose(x, y, rtol=0, atol=1e-5):
        return float(np.max(abs(x - y)))
    return max(float(cKDTree(x).query(y)[0].max()), float(cKDTree(y).query(x)[0].max()))


def compare(asset, model, d, stage, transforms):
    key = asset["id"]
    kind = asset["kind"]
    g = model.geom(key)
    i = g.id
    p = stage.GetPrimAtPath("/World/Static/" + key)
    if (
        not p
        or not p.HasAPI(UsdPhysics.CollisionAPI)
        or not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
    ):
        raise ValueError("missing or disabled USD collider")
    if not (g.contype[0] or g.conaffinity[0]):
        raise ValueError("disabled MuJoCo collider")
    if p.GetCustomDataByKey("godotNode") != asset["path"]:
        raise ValueError("source node mismatch")
    if g.type[0] != getattr(mj.mjtGeom, "mjGEOM_" + kind.upper()):
        raise ValueError("MJCF type mismatch")
    usd_type = {
        "box": "Cube",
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
    if (
        max(
            abs(float(mu) - asset["friction"])
            for mu in [
                g.friction[0],
                props.GetStaticFrictionAttr().Get(),
                props.GetDynamicFrictionAttr().Get(),
            ]
        )
        > 1e-5
    ):
        raise ValueError("friction mismatch")
    tm = np.asarray(transforms.GetLocalToWorldTransform(p)).T
    center = np.array(asset["pos"])
    r = Rotation.from_quat(np.roll(asset["quat"], -1)).as_matrix()
    rot = d.geom_xmat[i].reshape(3, 3)
    loc = d.geom_xpos[i]
    if kind == "mesh":
        mid = int(g.dataid[0])
        adr = model.mesh_vertadr[mid]
        local = model.mesh_vert[adr : adr + model.mesh_vertnum[mid]].astype(float)
        expected = np.array(asset["vertices"]) @ r.T + center
        other = (
            np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get()) @ tm[:3, :3].T + tm[:3, 3]
        )
        if UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() != "convexHull":
            raise ValueError("non-convex USD mesh")
        return vertex_residual(expected, local @ rot.T + loc), vertex_residual(
            expected, other
        )
    scale = np.linalg.norm(tm[:3, :3], axis=0)
    if kind != "box" and not np.allclose(scale, 1.0, atol=2e-6, rtol=0):
        raise ValueError("unexpected USD scale")
    # A cylinder/capsule's twist around its own axis has no physical effect.
    # Check the full basis for boxes and hfields. A sphere has no orientation.
    axes = {"sphere": [], "cylinder": [2], "capsule": [2]}.get(kind, [0, 1, 2])
    for matrix in (rot, tm[:3, :3] / scale):
        if not np.allclose(matrix[:, axes], r[:, axes], atol=2e-6, rtol=0):
            raise ValueError("collision axes mismatch")
    mj_err = float(np.max(abs(loc - center)))
    usd_err = float(np.max(abs(tm[:3, 3] - center)))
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
        mesh = UsdGeom.Mesh(p)
        if UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() != "none":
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
        if len(indices) != len(ll) * 2 or any(
            not np.array_equal(indices[s : s + len(ll), c], ll + k)
            for s, pattern in [(0, (0, 1, nx + 1)), (len(ll), (0, nx + 1, nx))]
            for c, k in enumerate(pattern)
        ):
            raise ValueError("terrain topology mismatch")
        return mj_err, usd_err
    if kind == "box":
        expected = asset["size"]
        a = g.size * 2
        b = np.linalg.norm(tm[:3, :3], axis=0) * UsdGeom.Cube(p).GetSizeAttr().Get()
    else:
        expected = [asset["radius"]]
        a = [g.size[0]]
        b = [p.GetAttribute("radius").Get()]
        if kind != "sphere":
            if p.GetAttribute("axis").Get() != "Z":
                raise ValueError("wrong axial setting")
            expected.append(asset["height"])
            a.append(g.size[1] * 2)
            b.append(p.GetAttribute("height").Get())
    return max(mj_err, float(np.max(abs(np.subtract(expected, a))))), max(
        usd_err, float(np.max(abs(np.subtract(expected, b))))
    )


def audit(path, *, tolerance_m=0.0005):
    path = Path(path)
    report = json.loads((path / "report.json").read_text())
    assets = json.loads((path / "shapes.json").read_text())
    problems = []
    for name in ("scene.xml", "scene.usdc"):
        if (
            hashlib.sha256((path / name).read_bytes()).hexdigest()
            != report["sha256"][name]
        ):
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
    if (
        len(assets) != m.ngeom
        or count != len(assets)
        or len({g["id"] for g in assets}) != len(assets)
    ):
        problems.append(["world", "count/id mismatch"])
    maxima = np.zeros(2)
    for a in assets:
        try:
            errors = np.asarray(compare(a, m, d, stage, transforms))
            if not np.all(np.isfinite(errors)) or max(errors) > tolerance_m:
                raise ValueError("geometry residual " + str(errors))
            maxima = np.maximum(maxima, errors)
        except (ValueError, TypeError, KeyError, RuntimeError, IndexError) as exc:
            problems.append([a["id"], str(exc).splitlines()[0]])
    return dict(
        serialization_ok=not problems,
        n=len(assets),
        mjcf=m.ngeom,
        usd=count,
        max_checked_error_mm={"mjcf": maxima[0] * 1000, "usd": maxima[1] * 1000},
        tolerance_mm=tolerance_m * 1000,
        errors=problems,
        conversion_issues=report.get("issues", []),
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
