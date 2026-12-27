"""Verify a simulated walk or prepare the recorded poses for the Sponza demo."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from grec.contacts import Monitor
from grec.go2 import NAMES, ROOT
from grec.trials import ROUTES
from research.deck_benchmark import actor_layers, rollout, verify_robot
from research.mj_walk import MJRunner, robot_model

B = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
INFO = ROOT / "evidence/sponza-go2.json"
LOG = ROOT / "evidence/sponza-go2.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def simulate(model, out, info):
    """Reuse the benchmark controller with the measured Sponza start, heading and length."""
    xml = model / "scene.xml"
    if digest(xml) != info["mjcf_sha256"]:
        print("The reconstructed MJCF differs from the reference file.")
    if not np.allclose(
        json.loads((model / "route.json").read_text()), info["route_xyz_yawDeg_length"]
    ):
        raise ValueError("Choose the Sponza route in media/straight-walk.md")
    weights, _ = actor_layers(info["policy"])
    sim = MJRunner(robot_model(xml), policy_name="eppl-v6")
    sim.monitor = Monitor(sim)
    # The v0.1.0 runner reads the route via the 'deck' key. Restore it after this trial.
    old = ROUTES.get("deck")
    try:
        ROUTES["deck"] = tuple(info["route_xyz_yawDeg_length"])
        result, trace, force = rollout(sim, info["seed"] - 1701, weights)
    finally:
        if old is None:
            ROUTES.pop("deck", None)
        else:
            ROUTES["deck"] = old
    generated = out / "rerun.csv"
    with LOG.open() as f:
        header = f.readline().strip()
    np.savetxt(
        generated,
        np.column_stack((trace, force)),
        fmt="%.10g",
        delimiter=",",
        header=header,
        comments="",
    )
    print("Recomputed", result["status_at_60s"], "at", result["last_time_s"], "s")
    print("Matches the published CSV byte for byte:", digest(generated) == digest(LOG))
    if result["status_at_60s"] != "reached":
        raise ValueError(f"Goal missed. Inspect {generated}")
    return generated


def export_parts(m, folder):
    """Build the visual shell shared by the straight walk and the three-aisle tour."""
    geoms = np.flatnonzero(m.geom_group == 2)
    scene = trimesh.Scene()
    names = []
    materials = {}
    for g in geoms:
        mid = m.geom_dataid[g]
        assert m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH and mid >= 0
        start = m.mesh_vertadr[mid]
        faces = m.mesh_faceadr[mid]
        v = m.mesh_vert[start : start + m.mesh_vertnum[mid]].astype(float)
        tri = m.mesh_face[faces : faces + m.mesh_facenum[mid]]
        color = m.material(int(m.geom_matid[g])).name
        # Retain the light shell, dark sensor covers and rubber feet of the model.
        rgba, metal, rough = {
            "black": ([28, 34, 40, 255], 0.22, 0.40),
            "gray": ([201, 209, 218, 255], 0.22, 0.36),
            "metal": ([182, 194, 201, 255], 0.67, 0.31),
            "white": ([226, 230, 228, 255], 0.12, 0.38),
        }[color]
        obj = trimesh.Trimesh(v @ B.T, tri, process=False)
        mat = trimesh.visual.material.PBRMaterial(
            name=color,
            baseColorFactor=np.array(rgba, dtype="uint8"),
            metallicFactor=metal,
            roughnessFactor=rough,
        )
        obj.visual = trimesh.visual.TextureVisuals(material=mat)
        node = f"part{g:03d}"
        scene.add_geometry(obj, node_name=node, geom_name=node)
        names.append(node)
        materials[node] = color
    scene.export(folder / "robot.glb", include_normals=True)
    return geoms, names, materials


def build(trace, folder):
    m = robot_model()
    d = mj.MjData(m)
    ids = [m.joint(n).qposadr[0] for n in NAMES]
    geoms, names, materials = export_parts(m, folder)
    coords = []
    for row in trace:
        d.qpos[:7] = row[1:8]
        d.qpos[ids] = row[14:26]
        mj.mj_forward(m, d)
        rots = B @ d.geom_xmat[geoms].reshape(-1, 3, 3) @ B.T
        quats = Rotation.from_matrix(rots).as_quat()
        pos = d.geom_xpos[geoms] @ B.T
        coords.append(np.column_stack((pos, quats)))
    frame_poses = np.array(coords)
    xyz = trace[:, 1:4] @ B.T
    follow = gaussian_filter1d(xyz, sigma=11, axis=0, mode="nearest")
    follow[:, 1] = np.median(xyz[:, 1])
    assert np.isfinite(frame_poses).all()
    records = {
        "names": names,
        "materials": materials,
        "hz": 50,
        "follow": follow.round(8).tolist(),
        "poses": frame_poses.round(9).tolist(),
    }
    (folder / "poses.json").write_text(json.dumps(records, separators=(",", ":")))
    print(
        "GREC_RIG",
        frame_poses.shape,
        "bounds",
        xyz.min(axis=0),
        xyz.max(axis=0),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        type=Path,
        help="Re-simulate using this exported Sponza model directory",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for the render rig",
    )
    args = p.parse_args()
    info = json.loads(INFO.read_text())
    if digest(LOG) != info["trajectory_sha256"]:
        p.error("The bundled motion log does not match its metadata")
    verify_robot()
    args.out.mkdir(parents=True, exist_ok=False)
    source = simulate(args.model, args.out, info) if args.model else LOG
    trace = np.loadtxt(source, delimiter=",", skiprows=1)
    if trace.shape[1] != 30 or not np.isfinite(trace).all():
        raise ValueError("Invalid motion log")
    if not np.allclose(trace[:, 0], np.arange(len(trace)) / info["control_hz"]):
        raise ValueError("Unexpected time step")
    build(trace, args.out)
    print("Render frames from 0 up to (excluding)", len(trace))


if __name__ == "__main__":
    main()
