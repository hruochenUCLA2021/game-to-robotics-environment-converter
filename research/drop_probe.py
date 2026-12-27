"""Drop a 1 kg sphere into a static GREC export. No route or inferred floor is required."""

import argparse
import csv
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from grec.verification import verified_input

from .isaac_static import open_static, start_cpu, with_kit

DT = 0.002
STEPS = 1000


def measure(samples, start, radius, expected=None):
    """An independent reference is used only after the simulation has finished."""
    trace = np.asarray(samples, dtype=float)
    if trace.shape != (STEPS + 1, 3) or not np.isfinite(trace).all():
        raise ValueError("Missing or non-finite sphere samples")
    if not np.allclose(trace[0], start, rtol=0, atol=1e-4):
        raise ValueError("Unexpected initial state")
    bottom = float(trace[-1, 2] - radius)
    window = trace[-101:]
    drift = float(np.linalg.norm(trace[-1, :2] - trace[0, :2]))
    spread = float(np.ptp(window[:, 2]))
    error = None if expected is None else (bottom - expected)
    reasons = []
    if spread >= 0.001:
        reasons.append("vertical_span_at_least_1mm")
    if drift > 0.02:
        reasons.append("lateral_drift_over_2cm")
    if trace[0, 2] - trace[-1, 2] < 0.001:
        reasons.append("no_clear_drop")
    if error is not None and abs(error) >= 0.01:
        reasons.append("height_error_at_least_1cm")
    return dict(
        status="review" if reasons else "measured" if expected is None else "passed",
        reasons=reasons,
        steps=STEPS,
        dt_s=DT,
        start_m=list(start),
        radius_m=radius,
        final_center_m=trace[-1].tolist(),
        final_bottom_m=bottom,
        expected_m=expected,
        error_mm=None if error is None else error * 1000,
        vertical_span_last_200ms_mm=spread * 1000,
        lateral_drift_mm=drift * 1000,
    )


def record(args, trace, version):
    if verified_input(args.model) != args.digests:
        raise ValueError("Model changed during the probe")
    result = measure(trace, args.at, args.radius, args.expected_z)
    result.update(
        backend=args.backend,
        engine=version,
        model_sha256=args.digests,
        scope="Single 1 kg sphere at one location. Local height and settling only.",
    )
    with (args.out / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t", "x", "y", "z"])
        for k, row in enumerate(trace):
            writer.writerow([k * DT, *row])
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("GREC_DROP", result["status"], result["error_mm"], args.out, flush=True)


def run_mujoco(args):
    import mujoco as mj

    doc = ET.parse(args.model / "scene.xml").getroot()
    probe = ET.SubElement(
        doc.find("worldbody"), "body", pos=" ".join(map(str, args.at))
    )
    ET.SubElement(probe, "freejoint")
    ET.SubElement(probe, "geom", type="sphere", size=str(args.radius), mass="1")
    model = mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))
    if model.nq != 7 or not math.isclose(model.opt.timestep, DT):
        raise ValueError("Expected static GREC model with 2 ms timestep")
    data = mj.MjData(model)
    trace = [data.qpos[:3].copy()]
    for _ in range(STEPS):
        mj.mj_step(model, data)
        trace.append(data.qpos[:3].copy())
    record(args, trace, "MuJoCo " + mj.__version__)


def run_physx(args):
    import omni.physics.tensors
    import omni.physx
    from isaacsim.core.api import SimulationContext
    from pxr import UsdGeom, UsdPhysics

    stage = open_static(args.model)
    ball = UsdGeom.Sphere.Define(stage, "/World/Probe")
    ball.CreateRadiusAttr(args.radius)
    ball.AddTranslateOp().Set(tuple(args.at))
    UsdPhysics.MassAPI.Apply(ball.GetPrim()).CreateMassAttr(1.0)
    UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim())
    UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
    ctx = start_cpu(DT)
    sim = omni.physx.get_physx_simulation_interface()
    view = omni.physics.tensors.create_simulation_view("numpy")
    view.set_subspace_roots("/")
    body = view.create_rigid_body_view("/World/Probe")
    if body.count != 1:
        raise ValueError("Probe was not created")
    ids = np.array([0], np.int32)
    body.set_transforms(np.array([[*args.at, 0.0, 0.0, 0.0, 1.0]], np.float32), ids)
    body.set_velocities(np.zeros((1, 6), np.float32), ids)
    trace = [body.get_transforms()[0, :3].copy()]
    for k in range(STEPS):
        sim.simulate(DT, k * DT)
        sim.fetch_results()
        trace.append(body.get_transforms()[0, :3].copy())
    del body, view, sim
    ctx.stop()
    SimulationContext.clear_instance()
    from importlib.metadata import PackageNotFoundError, version

    try:
        engine = "Isaac Sim " + version("isaacsim") + " / PhysX CPU"
    except PackageNotFoundError:
        engine = "Isaac Sim / PhysX CPU"
    record(args, trace, engine)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--at",
        type=float,
        nargs=3,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Initial centre in metres with Z up",
    )
    p.add_argument("--radius", type=float, default=0.1)
    p.add_argument(
        "--expected-z",
        type=float,
        help="Independent surface height for comparison after the drop",
    )
    p.add_argument("--backend", choices=("mujoco", "isaac"), default="mujoco")
    p.add_argument("--out", type=Path, required=True, help="New result directory")
    a = p.parse_args()
    if not np.isfinite([*a.at, a.radius]).all() or a.radius <= 0:
        p.error("Provide a finite centre and positive radius")
    if a.expected_z is not None and not math.isfinite(a.expected_z):
        p.error("Provide a finite height")
    a.model = a.model.resolve()
    a.out = a.out.resolve()
    try:
        a.digests = verified_input(a.model)
        a.out.mkdir(parents=True, exist_ok=False)
    except (OSError, KeyError, ValueError) as e:
        p.error(str(e))
    if a.backend == "isaac":
        with_kit(run_physx, a)
    else:
        run_mujoco(a)


if __name__ == "__main__":
    main()
