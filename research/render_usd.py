"""Render an existing, trusted GREC replay with the native Isaac Sim RTX renderer.

Requires Isaac Sim 5.1 with an RTX device. Sample the exact USD keys into an
in-memory override layer for each frame. No simulation steps advance the robot.
"""

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

from .isaac_static import close_kit


def subframes_at(times, i, requested, event):
    """Let RTX refresh temporal effects at a discrete visibility change.

    The first sampled frame past the switch may land after the actual USD
    key at lower output rates. Accumulate at that pose without advancing time.
    """
    switch = event.get("sample") if event else None
    if switch is not None and i and times[i - 1] < switch <= times[i]:
        return max(16, requested)
    return requested


def renderer():
    sys.argv = sys.argv[:1]
    if os.environ.get("XDG_CACHE_HOME"):
        folder = Path(os.environ["XDG_CACHE_HOME"]).resolve() / "grec-rtx"
        folder.mkdir(parents=True, exist_ok=True)
        sys.argv.extend(["--portable-root", str(folder)])
    from isaacsim import SimulationApp

    return SimulationApp(
        dict(
            headless=True,
            hide_ui=True,
            renderer="RayTracedLighting",
            width=640,
            height=360,
            multi_gpu=False,
            sync_load=True,
            enable_crashreporter=False,
            extra_args=[
                "--/app/enableTelemetry=false",
                "--/app/file/ignoreUnsavedOnExit=true",
                "--/app/settings/persistent=false",
                "--/app/extensions/registryEnabled=false",
                "--/app/renderer/skipWhileMinimized=false",
            ],
        )
    )


def render(app, args):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from .frame_io import write_media

    source = Usd.Stage.Open(str(args.replay.resolve()))
    cam = "/World/Walk/Camera"
    first = source.GetStartTimeCode()
    last = int(source.GetEndTimeCode())
    if (
        first != 0
        or last < 1
        or source.GetEndTimeCode() != last
        or source.GetTimeCodesPerSecond() != 50
        or not source.GetPrimAtPath(cam)
    ):
        raise ValueError("Expected a GREC 50 Hz USD replay with a camera")
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().subLayerPaths.append(str(args.replay.resolve()))
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    if not stage.GetPrimAtPath("/World/Visuals"):
        raise ValueError("Missing visual scene layer")
    colliders = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse())
    attrs = []
    for prim in Usd.PrimRange(source.GetPrimAtPath("/World/Walk")):
        for attr in prim.GetAttributes():
            if attr.GetNumTimeSamples() > 0:
                if not attr.GetName().startswith(
                    "xformOp:"
                ) or attr.GetTimeSamples() != list(range(last + 1)):
                    raise ValueError("Unexpected or incomplete motion channels")
                attrs.append((attr, stage.GetAttributeAtPath(attr.GetPath())))
    if len(attrs) < 3 or not colliders:
        raise ValueError("Missing link poses or static collision")
    print("GREC_RTX", len(attrs), "pose channels", colliders, "colliders", flush=True)
    # A replay can optionally hide the art of an explicitly selected target.
    # Keep the session override on visual prims only, never the physics layer.
    event = json.loads(args.replay.with_name("check.json").read_text()).get(
        "collection"
    )
    if event and event["sample"] is not None:
        for item in event["groups"]:
            prim = source.GetPrimAtPath("/World/Visuals/" + item["name"])
            if (
                not prim
                or not prim.IsA(UsdGeom.Mesh)
                or prim.HasAPI(UsdPhysics.CollisionAPI)
            ):
                raise ValueError("Expected a dedicated visual collection prim")
            attr = prim.GetAttribute("visibility")
            if not 0 < event["sample"] <= last or attr.GetTimeSamples() != [
                0,
                event["sample"],
            ]:
                raise ValueError("Mismatched collection keyframes")
            attrs.append((attr, stage.GetAttributeAtPath(attr.GetPath())))
        print("GREC_COLLECTION", event["target"], event["sample"], flush=True)
    size = (args.width, round(args.width * 9 / 32) * 2)
    if args.out.suffix.lower() == ".mp4":
        times = range(0, last + 1, 50 // args.fps)
    else:
        key = last // 2 if args.at is None else round(args.at * 50)
        if not 0 <= key <= last:
            raise ValueError("Timestamp outside the recorded trajectory")
        times = [key]

    def set_frame(frame):
        values = [src.Get(frame) for src, _ in attrs]
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            with Sdf.ChangeBlock():
                for (_, dst), value in zip(attrs, values):
                    if not dst.Set(value):
                        raise ValueError("Could not set visual pose")
        if any(dst.Get(0) != value for (_, dst), value in zip(attrs, values)):
            raise ValueError("Composed pose differs from requested key")

    set_frame(times[0])
    for _ in range(8):
        app.update()
    product = rep.create.render_product(cam, size)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    try:
        for _ in range(6):
            app.update()
        rep.orchestrator.step(
            rt_subframes=max(5, args.subframes), delta_time=0.0, pause_timeline=True
        )

        def pixels():
            for i, frame in enumerate(times):
                set_frame(frame)
                rep.orchestrator.step(
                    rt_subframes=subframes_at(times, i, args.subframes, event),
                    delta_time=0.0,
                    pause_timeline=True,
                )
                data = np.asarray(rgb.get_data())
                if (
                    data.shape[:2] != size[::-1]
                    or data.ndim != 3
                    or data.shape[2] < 3
                    or data.dtype != np.uint8
                ):
                    raise ValueError(f"Invalid RTX frame {frame}")
                if i % 100 == 0:
                    print("GREC_FRAME", frame, flush=True)
                yield np.ascontiguousarray(data[:, :, :3])

        write_media(args.out, pixels(), *size, args.fps)
        print("GREC_RENDERED", args.out, len(times), flush=True)
    finally:
        rgb.detach()
        product.destroy()
        for _ in range(5):
            app.update()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--at", type=float, help="Seconds for one PNG, default midpoint")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--fps", type=int, choices=[10, 25, 50], default=25)
    p.add_argument(
        "--subframes", type=int, default=3, help="RTX samples before a captured frame"
    )
    args = p.parse_args()
    if not args.replay.is_file() or args.out.exists() or args.out.is_symlink():
        p.error("Choose a local trusted USD replay and an unused output path")
    if args.out.suffix.lower() not in (".png", ".mp4") or (
        args.at is not None
        and (not math.isfinite(args.at) or args.out.suffix.lower() != ".png")
    ):
        p.error("Use .png with optional --at or .mp4 for a full replay")
    if args.width < 64 or args.width % 2 or args.subframes < 1:
        p.error("Use an even width of at least 64 and at least one subframe")
    info = json.loads(args.replay.with_name("check.json").read_text())
    if not info.get("trial_sha256"):
        p.error("Missing replay verification metadata")
    if args.at is not None and not 0 <= args.at <= (info["frames"] - 1) / 50:
        p.error("Timestamp outside the recorded trajectory")
    app = renderer()
    try:
        render(app, args)
    except Exception:
        # Kit shutdown may terminate Python before its usual exception hook.
        traceback.print_exc()
        raise
    finally:
        close_kit(app)


if __name__ == "__main__":
    main()
