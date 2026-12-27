"""Compose sampled Go2 poses with a GREC USD scene, without adding any collision.

The presentation layer contains visual meshes from the user's local Menagerie
checkout. Review the source asset terms before sharing a generated replay.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Gf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from grec.scene import write_json

from .mj_walk import MJRunner, robot_model
from .render_walk import camera_path, trace_for

ROOT = "/World/Walk"


def vec(point):
    return Gf.Vec3d(*map(float, point))


def quat(q):
    return Gf.Quatd(*map(float, q))


def shade(stage, source, index):
    path = ROOT + f"/Looks/Material_{index}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    from pxr import Sdf

    shader.CreateIdAttr("UsdPreviewSurface")
    color = Gf.Vec3f(*map(float, source.mat_rgba[index, :3]))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.47)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def robot(stage, source):
    """Rigid links in world coordinates, with body-local, compiled MJ mesh poses."""
    materials = {}
    bodies = {}
    checks = {}
    for i in range(source.ngeom):
        if source.geom_group[i] != 2 or source.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
            continue
        body = int(source.geom_bodyid[i])
        if not body:
            continue
        path = ROOT + "/Go2/" + Tf.MakeValidIdentifier(source.body(body).name)
        if body not in bodies:
            x = UsdGeom.Xform.Define(stage, path)
            bodies[body] = (
                x.AddTranslateOp(),
                x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble),
            )
        key = path + f"/Shape_{i:03}"
        mesh = UsdGeom.Mesh.Define(stage, key)
        j = int(source.geom_dataid[i])
        a, b, c = (
            source.mesh_vertadr[j],
            source.mesh_faceadr[j],
            source.mesh_normaladr[j],
        )
        nv, nf, nn = (
            source.mesh_vertnum[j],
            source.mesh_facenum[j],
            source.mesh_normalnum[j],
        )
        points = source.mesh_vert[a : a + nv]
        faces = source.mesh_face[b : b + nf]
        mesh.CreatePointsAttr(
            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, np.float32))
        )
        mesh.CreateFaceVertexCountsAttr([3] * nf)
        mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(np.asarray(faces, np.int32).ravel())
        )
        mesh.CreateSubdivisionSchemeAttr("none")
        normal_ids = source.mesh_facenormal[b : b + nf]
        if nn and normal_ids.min() >= 0 and normal_ids.max() < nn:
            normals = source.mesh_normal[c : c + nn][normal_ids.ravel()]
            mesh.CreateNormalsAttr(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32))
            )
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh.AddTranslateOp().Set(vec(source.geom_pos[i]))
        mesh.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(quat(source.geom_quat[i]))
        mid = int(source.geom_matid[i])
        if mid >= 0:
            if mid not in materials:
                materials[mid] = shade(stage, source, mid)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[mid])
        checks[i] = key
    if not bodies:
        raise ValueError("No articulated Go2 visual meshes")
    return bodies, checks


def configure(stage, count):
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetFramesPerSecond(50.0)
    stage.SetTimeCodesPerSecond(50.0)
    stage.SetStartTimeCode(0.0)
    stage.SetEndTimeCode(float(count - 1))


def eye_pose(center, azimuth, elevation, distance):
    az, el = np.deg2rad([azimuth, elevation])
    forward = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    return (
        Gf.Matrix4d()
        .SetLookAt(vec(center - distance * forward), vec(center), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )


def setup_camera(stage, fovy):
    camera = UsdGeom.Camera.Define(stage, ROOT + "/Camera")
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateFocalLengthAttr(float(10.125 / np.tan(np.deg2rad(0.5 * fovy))))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 2000.0))
    dome = UsdLux.DomeLight.Define(stage, ROOT + "/Sky")
    dome.CreateIntensityAttr(460.0)
    dome.CreateColorAttr(Gf.Vec3f(0.82, 0.91, 1.0))
    sun = UsdLux.DistantLight.Define(stage, ROOT + "/Sun")
    sun.CreateIntensityAttr(1100.0)
    sun.CreateAngleAttr(1.2)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.87))
    sun.AddRotateXYZOp().Set(Gf.Vec3f(28.0, 15.0, 5.0))
    # Gentle fill keeps link outlines legible under dense canopies. All
    # presentation lights live in the replay layer, never in the source map.
    fill = UsdLux.SphereLight.Define(stage, ROOT + "/Camera/Fill")
    fill.CreateRadiusAttr(0.42)
    fill.CreateIntensityAttr(2360.0)
    fill.CreateColorAttr(Gf.Vec3f(0.8, 0.89, 1.0))
    fill.AddTranslateOp().Set(Gf.Vec3d(0.12, 0.62, -0.35))
    return camera.AddTransformOp()


def pose_at(sim, row):
    sim.d.qpos[:7] = row[1:8]
    sim.d.qpos[sim.qid] = row[8:]
    mj.mj_forward(sim.m, sim.d)


def export(
    model,
    trial,
    out,
    *,
    azimuth,
    elevation,
    distance,
    end_distance,
    orbit,
    lead,
    lift,
    fovy,
    collect_target=False,
    body_report=None,
):
    route, rows = trace_for(model, trial)
    event = None
    if body_report is not None and not collect_target:
        raise ValueError("--body-report requires --collect-target")
    if collect_target:
        from grec.tasks import collection

        event = collection(model, trial, body_report)
    if (
        not np.isfinite(
            [azimuth, elevation, distance, end_distance, orbit, lead, lift, fovy]
        ).all()
        or min(distance, end_distance) <= 0
        or not -90 < elevation < 90
        or not 0 < fovy < 180
    ):
        raise ValueError("Invalid camera settings")
    sim = MJRunner(robot_model())
    out.mkdir(parents=True, exist_ok=False)
    motion = Usd.Stage.CreateNew(str(out / "motion.usdc"))
    configure(motion, len(rows))
    motion.SetDefaultPrim(UsdGeom.Xform.Define(motion, "/World").GetPrim())
    UsdGeom.Xform.Define(motion, ROOT)
    UsdGeom.Xform.Define(motion, ROOT + "/Go2")
    UsdGeom.Scope.Define(motion, ROOT + "/Looks")
    bodies, checks = robot(motion, sim.m)
    camera = setup_camera(motion, fovy)
    centers, angles, distances = camera_path(
        rows, azimuth, distance, lead, lift, orbit, end_distance
    )
    previous = {}
    for j, row in enumerate(rows):
        pose_at(sim, row)
        for k, (t, q) in bodies.items():
            rotation = sim.d.xquat[k].copy()
            if k in previous and np.dot(rotation, previous[k]) < 0:
                rotation *= -1
            previous[k] = rotation
            t.Set(vec(sim.d.xpos[k]), j)
            q.Set(quat(rotation), j)
            if not j:
                t.Set(vec(sim.d.xpos[k]))
                q.Set(quat(rotation))
        look = eye_pose(centers[j], angles[j], elevation, distances[j])
        camera.Set(look, j)
        if not j:
            camera.Set(look)
    motion.GetRootLayer().Save()
    stage = Usd.Stage.CreateNew(str(out / "replay.usda"))
    stage.GetRootLayer().subLayerPaths = [
        "./motion.usdc",
        Path(os.path.relpath(model / "with_visuals.usda", out)).as_posix(),
    ]
    configure(stage, len(rows))
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    if event is not None and event["sample"] is not None:
        for item in event["groups"]:
            prim = stage.GetPrimAtPath("/World/Visuals/" + item["name"])
            if (
                not prim
                or not prim.IsA(UsdGeom.Mesh)
                or prim.HasAPI(UsdPhysics.CollisionAPI)
            ):
                raise ValueError("Only a dedicated USD visual mesh can be collected")
            visibility = UsdGeom.Imageable(prim).CreateVisibilityAttr()
            visibility.Set(UsdGeom.Tokens.inherited, 0)
            visibility.Set(UsdGeom.Tokens.invisible, event["sample"])
    stage.GetRootLayer().Save()
    del stage, motion, bodies, camera
    stage = Usd.Stage.Open(str(out / "replay.usda"))
    count = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse())
    expected = json.loads((model / "audit.json").read_text())["usd"]
    if count != expected or not stage.GetPrimAtPath("/World/Visuals"):
        raise ValueError("Missing scene layer or changed physics")
    samples = sorted({0, len(rows) // 2, len(rows) - 1})
    residual = np.zeros(2)
    for j in samples:
        pose_at(sim, rows[j])
        transforms = UsdGeom.XformCache(Usd.TimeCode(j))
        for geom, path in checks.items():
            transform = np.asarray(
                transforms.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
            ).T
            residual = np.maximum(
                residual,
                [
                    np.max(abs(transform[:3, 3] - sim.d.geom_xpos[geom])),
                    np.max(
                        abs(transform[:3, :3] - sim.d.geom_xmat[geom].reshape(3, 3))
                    ),
                ],
            )
    if not np.isfinite(residual).all() or residual.max() > 1e-6:
        raise ValueError("Replay link transform mismatch")
    write_json(
        out / "check.json",
        dict(
            frames=len(rows),
            time_codes_per_second=50,
            route=route,
            camera=ROOT + "/Camera",
            backend=json.loads((trial.parent / "summary.json").read_text())["backend"],
            visual_meshes=len(checks),
            checked_frames=samples,
            position_max_m=float(residual[0]),
            rotation_element_max=float(residual[1]),
            scene_colliders=count,
            **({"collection": event} if event else {}),
            trial_sha256=hashlib.sha256(trial.read_bytes()).hexdigest(),
            scope="Visual-only replay sampled from the trial. The map keeps its colliders, the replay adds no simulated robot body.",
        ),
    )
    print("GREC_USD_REPLAY", out, len(rows), residual)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--collect-target",
        action="store_true",
        help="Hide the selected trigger art on its first measured entry.",
    )
    p.add_argument(
        "--body-report",
        type=Path,
        help="Use verified research.area_check overlaps for --collect-target.",
    )
    for key, default in (
        ("azimuth", 135.0),
        ("elevation", -22.0),
        ("distance", 1.68),
        ("end-distance", 1.38),
        ("orbit", 70.0),
        ("lead", 0.06),
        ("lift", 0.05),
        ("fovy", 50.0),
    ):
        p.add_argument("--" + key, type=float, default=default)
    a = p.parse_args()
    export(**vars(a))
