"""Open a verified scene as a USD sublayer, without editing its static colliders."""

import gc
import json
import os
import sys
from pathlib import Path


def open_kit():
    """Use the CPU physics extensions only. No editor, sensor suite or viewport."""
    sys.argv = sys.argv[:1]
    if os.environ.get("XDG_CACHE_HOME"):
        cache = Path(os.environ["XDG_CACHE_HOME"]).resolve() / "grec-kit"
        cache.mkdir(parents=True, exist_ok=True)
        sys.argv.extend(["--portable-root", str(cache)])
    from isaacsim import SimulationApp

    return SimulationApp(
        dict(
            headless=True,
            width=320,
            height=240,
            multi_gpu=False,
            fast_shutdown=True,
            disable_viewport_updates=True,
            enable_crashreporter=False,
            extra_args=[
                "--/app/enableTelemetry=false",
                "--/app/file/ignoreUnsavedOnExit=true",
                "--/app/settings/persistent=false",
                "--/app/extensions/registryEnabled=false",
            ],
        ),
        experience=str(Path(__file__).with_name("grec_cpu.kit").resolve()),
    )


def with_kit(callback, args):
    app = open_kit()
    try:
        callback(args)
    finally:
        close_kit(app)


def close_kit(app):
    """Release Python views and drain stage notifications before Kit unloads."""
    try:
        gc.collect()
        for _ in range(5):
            app.update()
        if app.context.can_close_stage():
            app.context.close_stage()
        for _ in range(5):
            app.update()
    finally:
        app.close()


def open_static(model):
    import omni.usd
    from pxr import UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.GetRootLayer().subLayerPaths.append(str(model / "scene.usdc"))
    n = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse())
    audit = json.loads((model / "audit.json").read_text())
    if not n or n != audit.get("usd", audit["n"]):
        raise ValueError("The composed USD stage has an unexpected collider count")

    return stage


def start_cpu(dt):
    import carb
    from isaacsim.core.api import SimulationContext

    ctx = SimulationContext(
        physics_dt=dt,
        rendering_dt=0.02,
        stage_units_in_meters=1.0,
        device="cpu",
        backend="numpy",
        physics_prim_path="/World/PhysicsScene",
    )
    for key in ("updateToUsd", "updateVelocitiesToUsd", "updateForceSensorsToUsd"):
        carb.settings.get_settings().set_bool("/physics/" + key, False)
    ctx.reset()

    return ctx


def query_passage(args):
    import isaacsim
    import omni.physx
    from isaacsim.core.api import SimulationContext
    from pxr import Gf

    model, data, out = args
    open_static(model)
    ctx = start_cpu(0.005)
    sim = omni.physx.get_physx_simulation_interface()
    sim.simulate(0.005, 0.0)
    sim.fetch_results()
    query = omni.physx.get_physx_scene_query_interface()
    names = {row["id"]: row["path"] for row in json.loads((model / "shapes.json").read_text())}
    sidecar = model / "usd_meshes.json"
    if sidecar.exists():
        for row in json.loads(sidecar.read_text()):
            for key in row.get("usd_ids", [row["id"]]):
                names[key] = row["path"]
    rows = []
    half = data["half_ray_m"]
    for x, y, z, a, b in data["stations"]:
        blockers = []

        def collect(hit):
            key = str(hit.collision).split("/")[-1]
            blockers.append(names.get(key, key))
            return False

        hit = query.overlap_sphere(
            data["radius_m"], Gf.Vec3f(x, y, z + data["center_m"]), collect, False
        )
        row = [bool(hit), blockers[0] if blockers else ""]
        for offset in data["offsets_m"]:
            h = query.raycast_closest(
                (x + a * offset, y + b * offset, z + half), (0.0, 0.0, -1.0), 2 * half
            )
            row.append(half - float(h["distance"]) if h["hit"] else None)
        rows.append(row)
    version = (Path(isaacsim.__file__).parent / "VERSION").read_text().strip()
    del query, sim
    ctx.stop()
    SimulationContext.clear_instance()
    with out.open("x") as f:
        json.dump(
            dict(version=version, physics="Isaac Sim CPU PhysX", rows=rows),
            f,
            allow_nan=False,
            indent=2,
        )


if __name__ == "__main__":
    model, question, output = map(Path, sys.argv[1:])
    if output.exists():
        raise FileExistsError(output)
    with_kit(query_passage, (model, json.loads(question.read_text()), output))
