"""Render a verified scene and a measured Go2 trajectory with MuJoCo.

No simulation or gait interpolation. Camera smoothing never changes the logged
poses. PNG takes one sample, MP4 streams a continuous run at its recorded speed.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from grec.verification import verified_input
from research.frame_io import write_media
from research.mj_walk import MJRunner, robot_model


def trace_for(model, trial, *, require_visuals=True):
    hashes = verified_input(model, require_route=True, require_visuals=require_visuals)
    route = json.loads((model / "route.json").read_text())
    summary = json.loads((trial.parent / "summary.json").read_text())
    if route != summary["route_params"] or summary.get("control_hz") != 50:
        raise ValueError("Trial must use the selected route and a 50 Hz controller")
    receipt = trial.parent / "input.json"
    if receipt.exists() and json.loads(receipt.read_text())["model_sha256"] != hashes:
        raise ValueError("Trial belongs to a different collision model")
    record = next(
        (r for r in summary["trials"] if f"trial_{r['trial']:02}.csv" == trial.name),
        None,
    )
    if record is None:
        raise ValueError("No matching trial in summary.json")
    raw = np.genfromtxt(trial, delimiter=",", names=True, ndmin=1)
    keys = ["t", "x", "y", "z", "qw", "qx", "qy", "qz", *(f"j{i}" for i in range(12))]
    rows = np.column_stack([raw[k] for k in keys])
    if (
        not len(rows)
        or not np.isfinite(rows).all()
        or not np.allclose(rows[:, 0], np.arange(len(rows)) * 0.02, atol=1e-5, rtol=0)
        or abs(rows[-1, 0] - record["elapsed_s"]) > 1e-4
        or not np.allclose(np.linalg.norm(rows[:, 4:8], axis=1), 1, atol=1e-4, rtol=0)
    ):
        raise ValueError("Invalid pose data or incomplete trajectory")
    return route, rows


def key_light(scene, center, span):
    light = scene.lights[scene.nlight]
    light.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
    light.castshadow = 1
    light.pos[:] = center + np.array([0.25, -0.44, 0.862]) * span * 0.5
    light.dir[:] = [-0.25, 0.44, -0.862]
    light.ambient[:] = 0
    light.diffuse[:] = [0.68, 0.62, 0.55]
    light.specular[:] = 0.16
    light.attenuation[:] = [1.0, 0.0, 0.0]
    light.cutoff = 50
    light.texid = -1
    scene.nlight += 1


def camera_path(rows, azimuth, distance, lead, lift, orbit=0.0, end_distance=None):
    # Smooth only the camera target. Start and stop the orbit at zero
    # angular speed, with the same path for stills and full videos.
    u = np.linspace(0.0, 1.0, len(rows))
    ease = u * u * (3 - 2 * u)
    angles = azimuth + orbit * ease
    distances = (
        distance
        + ((end_distance if end_distance is not None else distance) - distance) * ease
    )
    centers = gaussian_filter1d(rows[:, 1:4], 6, axis=0, mode="nearest")
    centers[:, 0] += lead * np.cos(np.deg2rad(angles))
    centers[:, 1] += lead * np.sin(np.deg2rad(angles))
    centers[:, 2] += lift
    return centers, angles, distances


def frames(
    path,
    rows,
    indices,
    width,
    height,
    azimuth,
    elevation,
    distance,
    lead,
    lift,
    *,
    orbit=0.0,
    end_distance=None,
    fovy=45.0,
    collection_event=None,
    sky=False,
):
    model = robot_model(path / "with_visuals.xml", sky=sky)
    pickup = {}
    if collection_event is not None and collection_event["sample"] is not None:
        for group in collection_event["groups"]:
            if not group["mjcf"]:
                continue
            geom = model.geom(group["name"])
            if geom.contype[0] or geom.conaffinity[0] or geom.group[0] != 2:
                raise ValueError("Collection can only hide isolated visual geometry")
            pickup[geom.id] = int(geom.group[0])
        if not pickup:
            raise ValueError("No visible target geometry in MuJoCo")
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    model.vis.global_.fovy = fovy
    centers, angles, distances = camera_path(
        rows, azimuth, distance, lead, lift, orbit, end_distance
    )
    model.vis.map.znear = min(0.00018, 0.02 / model.stat.extent)
    model.vis.map.zfar = max(3.5, (distances.max() + 10.0) / model.stat.extent)
    model.vis.headlight.ambient[:] = [0.41, 0.45, 0.49]
    model.vis.headlight.diffuse[:] = 0.20
    model.vis.headlight.specular[:] = 0.08
    # Keep the directional shadow frustum fixed in world space for the
    # entire take. A moving clip plane would cut through nearby tree crowns.
    span = max(
        28.0,
        float(np.linalg.norm(np.ptp(rows[:, 1:4], axis=0))) + 12.0,
        distances.max() * 2,
    )
    center = rows[:, 1:4].mean(axis=0)
    model.vis.quality.shadowsize = 4096
    model.vis.map.shadowclip = span / model.stat.extent
    sim = MJRunner(model)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.elevation = elevation
    opt = mj.MjvOption()
    mj.mjv_defaultOption(opt)
    opt.geomgroup[0] = opt.geomgroup[3] = 0
    with mj.Renderer(
        model, height=height, width=width, max_geom=max(4096, model.ngeom + 32)
    ) as renderer:
        for i in indices:
            # Group 0 is hidden from this camera. Never alter the model on
            # disk, an object's pose, or a collision filter.
            for gid, original in pickup.items():
                model.geom_group[gid] = (
                    0 if i >= collection_event["sample"] else original
                )
            sim.d.qpos[:7] = rows[i, 1:8]
            sim.d.qpos[sim.qid] = rows[i, 8:]
            mj.mj_forward(model, sim.d)
            cam.lookat[:] = centers[i]
            cam.azimuth = angles[i]
            cam.distance = distances[i]
            renderer.update_scene(sim.d, camera=cam, scene_option=opt)
            key_light(renderer.scene, center, span)
            yield renderer.render()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument(
        "--collect-target",
        action="store_true",
        help="Hide the selected trigger visual on first recorded entry.",
    )
    p.add_argument(
        "--body-report",
        type=Path,
        help="Use verified research.area_check overlaps for --collect-target.",
    )
    p.add_argument("--out", type=Path, required=True, help="New PNG or MP4 file")
    p.add_argument(
        "--at", type=float, help="PNG timestamp in seconds (default midpoint)"
    )
    p.add_argument(
        "--sky",
        action="store_true",
        help="Add a gradient backdrop for outdoor presentation only.",
    )
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--fps", type=int, choices=[10, 25, 50], default=25)
    p.add_argument(
        "--azimuth", type=float, help="World heading in degrees (default route + 35)"
    )
    p.add_argument("--elevation", type=float, default=-25.0)
    p.add_argument("--distance", type=float, default=2.5)
    p.add_argument(
        "--end-distance", type=float, help="Final camera distance for a gradual move"
    )
    p.add_argument(
        "--orbit",
        type=float,
        default=0.0,
        help="Smooth azimuth change in degrees across the complete take",
    )
    p.add_argument(
        "--fovy", type=float, default=45.0, help="Vertical field of view in degrees"
    )
    p.add_argument("--lead", type=float, default=0.2)
    p.add_argument("--lift", type=float, default=0.1)
    a = p.parse_args()
    if a.body_report is not None and not a.collect_target:
        p.error("--body-report requires --collect-target")
    video = a.out.suffix.lower() == ".mp4"
    if (not video and a.out.suffix.lower() != ".png") or (video and a.at is not None):
        p.error("Use .png with optional --at, or .mp4 for the complete trial")
    if not 0 < a.fovy < 180 or (
        a.end_distance is not None
        and (not np.isfinite(a.end_distance) or a.end_distance <= 0)
    ):
        p.error("Use 0 < vertical field of view < 180 and a positive end distance")
    if a.width < 64 or a.width % 2 or not -90 <= a.elevation <= 90 or a.distance <= 0:
        p.error("Expected even width >=64, elevation in [-90,90] and positive distance")
    try:
        route, rows = trace_for(a.model, a.trial)
        event = None
        if a.collect_target:
            from grec.tasks import collection

            event = collection(a.model, a.trial, a.body_report)
            print("GREC_COLLECTION", json.dumps(event))
        az = a.azimuth if a.azimuth is not None else route[3] + 35
        height = max(2, round(a.width * 9 / 32) * 2)
        t = rows[-1, 0] * 0.5 if a.at is None else a.at
        if (
            not 0 <= t <= rows[-1, 0]
            or not np.isfinite([az, a.distance, a.lead, a.lift, a.orbit]).all()
        ):
            raise ValueError("Invalid camera or timestamp")
        ix = (
            range(0, len(rows), 50 // a.fps)
            if video
            else [int(np.argmin(abs(rows[:, 0] - t)))]
        )
        images = frames(
            a.model,
            rows,
            ix,
            a.width,
            height,
            az,
            a.elevation,
            a.distance,
            a.lead,
            a.lift,
            orbit=a.orbit,
            end_distance=a.end_distance,
            fovy=a.fovy,
            collection_event=event,
            sky=a.sky,
        )
        try:
            write_media(a.out, images, a.width, height, a.fps)
        finally:
            images.close()
        print("GREC_RENDER", a.out, len(ix), "frames")
    except (OSError, KeyError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
