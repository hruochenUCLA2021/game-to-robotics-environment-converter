"""Check the sightlines of a 16:9 replay before spending time rendering it.

Checks the MJCF display triangles for both trajectory types. Cutout textures,
motion blur, differences in the USD art and the robot's own silhouette are
outside this diagnostic. The result does not change or filter any pose.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene

from grec.tasks import collection
from research.mj_walk import MJRunner, robot_model
from research.render_walk import camera_path, trace_for


def geometry(m, d):
    """World-space static display triangles, separate from the contact model."""
    meshes = []
    for i in np.flatnonzero((m.geom_bodyid == 0) & (m.geom_group == 2)):
        if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
            raise ValueError("Unsupported display primitive in the static scene")
        k = m.geom_dataid[i]
        v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        f = m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]]
        verts = v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
        meshes.append(
            (m.geom(i).name, np.ascontiguousarray(verts[f], dtype=np.float32))
        )
    if not meshes:
        raise ValueError("Need a model with visible static triangles")
    return meshes


def robot_probes(sim, rows):
    m, d = sim.m, sim.d
    ids = np.flatnonzero((m.geom_group == 2) & (m.geom_bodyid != 0))
    feet = [m.geom(k).id for k in ("FL", "FR", "RL", "RR")]
    targets = []
    for row in rows:
        d.qpos[:7] = row[1:8]
        d.qpos[sim.qid] = row[8:]
        mj.mj_fwdPosition(m, d)
        # Probe the lower links above the sole so compliant ground does not
        # count as scenery in front of the robot.
        links = d.geom_xpos[ids].copy()
        links[:, 2] = np.maximum(links[:, 2], row[3] - 0.24)
        targets.append(
            np.vstack((links, d.geom_xpos[feet] + [0.0, 0.0, 0.047], row[1:4]))
        )
    return np.array(targets)


def cast(meshes, eye, targets, *, removed=()):
    """Keep the closest opaque hit, ignoring the final 1.3% of each segment."""
    blocked = np.zeros(targets.shape[:2], bool)
    data = [(n, v) for n, v in meshes if n not in removed]
    if not data or not len(eye):
        return blocked, []
    scene = EmbreeScene()
    # Keep a reference to the backing mesh until the last query finishes.
    mesh = TriangleMesh(scene, np.vstack([x[1] for x in data]).astype("f", copy=False))
    ends = np.cumsum([len(v) for _, v in data])
    names = np.array([n for n, _ in data])
    seen = set()
    for i in range(0, len(eye), 512):
        s = slice(i, i + 512)
        origins = np.broadcast_to(eye[s, None, :], targets[s].shape)
        hit = scene.run(
            np.ascontiguousarray(origins.reshape(-1, 3), dtype="f"),
            np.ascontiguousarray((targets[s] - origins).reshape(-1, 3), dtype="f"),
            output=1,
        )
        mask = (hit["primID"] >= 0) & (hit["tfar"] < 0.987)
        blocked[s] = mask.reshape(blocked[s].shape)
        ids = np.searchsorted(ends, hit["primID"][mask], side="right")
        seen.update(names[np.unique(ids)].tolist())
    del mesh
    return blocked, sorted(seen)


def intervals(mask, t):
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)
    return [[float(t[i]), float(t[j - 1])] for i, j in edges]


def inspect(
    rows,
    targets,
    meshes,
    *,
    azimuth,
    elevation,
    distance,
    end_distance,
    lead,
    lift,
    orbit,
    fovy,
    event=None,
):
    if (
        not np.isfinite(
            [azimuth, elevation, distance, end_distance, lead, lift, orbit, fovy]
        ).all()
        or min(distance, end_distance) <= 0
        or not -90 < elevation < 90
        or not 0 < fovy < 180
    ):
        raise ValueError("Need a valid, finite camera path")
    centers, theta, length = camera_path(
        rows, azimuth, distance, lead, lift, orbit, end_distance
    )
    a, e = np.deg2rad(theta), np.deg2rad(elevation)
    forward = np.column_stack(
        (np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.full(len(a), np.sin(e)))
    )
    right = np.column_stack((np.sin(a), -np.cos(a), np.zeros(len(a))))
    up = np.cross(right, forward)
    eye = centers - length[:, None] * forward
    delta = targets - eye[:, None, :]
    limit = (delta * forward[:, None, :]).sum(-1) * np.tan(np.deg2rad(fovy / 2))
    outside = (
        (limit <= 0)
        | (abs((delta * up[:, None, :]).sum(-1)) > limit)
        | (abs((delta * right[:, None, :]).sum(-1)) > limit * 16 / 9)
    )
    cut = len(eye)
    hidden = set()
    if event is not None and event["sample"] is not None:
        cut = int(event["sample"])
        hidden = {g["name"] for g in event["groups"] if g["mjcf"]}
        if (
            not 0 <= cut < len(eye)
            or not hidden
            or not hidden.issubset({name for name, _ in meshes})
        ):
            raise ValueError("Collection does not match a display mesh and sample")
    before, seen = cast(meshes, eye[:cut], targets[:cut])
    # Rebuild without the collected art. Merely ignoring its first ray hit
    # could conceal a real wall behind a pickup.
    after, other = cast(meshes, eye[cut:], targets[cut:], removed=hidden)
    n = np.vstack((before, after)).sum(1)
    return dict(
        frames=len(rows),
        rays=int(targets.shape[0] * targets.shape[1]),
        blocked_frames=int((n > 0).sum()),
        max_blocked=int(n.max()),
        blocked_spans_s=intervals(n > 0, rows[:, 0]),
        blocking_meshes=sorted(set(seen + other)),
        offscreen_frames=int(outside.any(1).sum()),
        offscreen_spans_s=intervals(outside.any(1), rows[:, 0]),
        collected_sample=cut if hidden else None,
        removed=sorted(hidden),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--collect-target", action="store_true")
    parser.add_argument("--body-report", type=Path)
    parser.add_argument(
        "--require-clear",
        action="store_true",
        help="Return nonzero on any blocked or offscreen probe.",
    )
    params = dict(
        azimuth=None,
        elevation=-25.0,
        distance=2.5,
        end_distance=None,
        lead=0.2,
        lift=0.1,
        orbit=0.0,
        fovy=45.0,
    )
    for key, value in params.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=value)
    a = parser.parse_args()
    if a.body_report and not a.collect_target:
        parser.error("--body-report requires --collect-target")
    try:
        route, rows = trace_for(a.model, a.trial)
        camera = {k: getattr(a, k) for k in params}
        if a.azimuth is None:
            camera["azimuth"] = route[3] + 35
        if a.end_distance is None:
            camera["end_distance"] = a.distance
        event = (
            collection(a.model, a.trial, a.body_report) if a.collect_target else None
        )
        sim = MJRunner(robot_model(a.model / "with_visuals.xml"))
        mj.mj_forward(sim.m, sim.d)
        meshes = geometry(sim.m, sim.d)
        targets = robot_probes(sim, rows)
        result = inspect(rows, targets, meshes, **camera, event=event)
        result.update(
            camera=camera,
            trial_sha256=hashlib.sha256(a.trial.read_bytes()).hexdigest(),
            probe_model="MJCF display mesh, 16:9",
        )
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        print(
            "GREC_CAMERA",
            a.trial.name,
            result["blocked_frames"],
            "blocked,",
            result["offscreen_frames"],
            "offscreen",
        )
        if a.require_clear and (result["blocked_frames"] or result["offscreen_frames"]):
            raise SystemExit(1)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
