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


def cast_segments(args):
    import omni.physx
    from isaacsim.core.api import SimulationContext

    open_static(args.model)
    ctx = start_cpu(0.002)
    sim = omni.physx.get_physx_simulation_interface()
    sim.simulate(0.002, 0.0)
    sim.fetch_results()
    query = omni.physx.get_physx_scene_query_interface()
    hits = []
    names = {
        g["id"]: g["path"] for g in json.loads((args.model / "shapes.json").read_text())
    }
    sidecar = args.model / "usd_meshes.json"
    if sidecar.is_file():
        names.update(
            {
                key: g["path"]
                for g in json.loads(sidecar.read_text())
                for key in g.get("usd_ids", [g["id"]])
            }
        )
    for origin, direction, limit in args.segments:
        h = query.raycast_closest(tuple(origin), tuple(direction), limit)
        name = str(h.get("collision", "")).split("/")[-1]
        hits.append(
            [float(h["distance"]), names.get(name, name)] if h["hit"] else [-1.0, ""]
        )
    args.hits.write_text(json.dumps(hits, ensure_ascii=False, allow_nan=False) + "\n")
    del query, sim
    ctx.stop()
    SimulationContext.clear_instance()


if __name__ == "__main__":
    import argparse

    from grec.verification import verified_input

    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("segments", type=Path)
    parser.add_argument("hits", type=Path)
    args = parser.parse_args()
    verified_input(args.model)
    if args.hits.exists():
        parser.error("Supply a new file for ray hits")
    args.segments = json.loads(args.segments.read_text())
    with_kit(cast_segments, args)
