"""Headless Isaac Sim 5.1 / CPU PhysX paired trajectory tests using numerical Go2 link data."""

from pathlib import Path
import os, math, json
from research.isaac_static import close_kit, open_kit

root = Path(__file__).resolve().parents[1]
CAPTURE_CONTACTS = os.getenv("GREC_DISABLE_CONTACT_REPORT") != "1"

app = open_kit()
import numpy as np
import omni.usd, omni.physx, omni.physics.tensors
from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf, UsdShade
from isaacsim.core.api import SimulationContext
from grec.go2 import DT, DECIMATION, NAMES, torque
from grec.locomotion import DEFAULT_POLICY, create_policy
from grec.trials import basis, run, ROUTES


def build(st, origin, neutral):
    data = json.loads((root / "results/go2/links.json").read_text())
    base = "/World/Go2"
    main = UsdGeom.Xform.Define(st, base).GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(main)
    phys = PhysxSchema.PhysxArticulationAPI.Apply(main)
    phys.CreateEnabledSelfCollisionsAttr(False)
    phys.CreateSolverPositionIterationCountAttr(8)
    phys.CreateSolverVelocityIterationCountAttr(2)
    pos = {}
    mat = UsdShade.Material.Define(st, "/World/RobotSurface")
    material = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    material.CreateDynamicFrictionAttr(0.8)
    material.CreateStaticFrictionAttr(0.8)
    material.CreateRestitutionAttr(0.0)
    for l in data:
        name = l["name"]
        path = base + "/" + name
        parent = l["parent"]
        body = UsdGeom.Xform.Define(st, path)
        loc = pos[parent] + l["pos"] if parent else np.array(origin)
        pos[name] = loc
        body.AddTranslateOp().Set(Gf.Vec3d(*loc))
        body.AddOrientOp().Set(Gf.Quatf(1.0))
        prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        if name.endswith("_calf") and CAPTURE_CONTACTS:
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rb.CreateLinearDampingAttr(0.0)
        rb.CreateAngularDampingAttr(0.0)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(l["mass"])
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*l["com"]))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*l["inertia"]))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(*l["axes"]))
        for i, g in enumerate(l["geoms"]):
            cp = path + "/C" + str(i)
            k = g["kind"]
            s = g["size"]
            if k == "box":
                obj = UsdGeom.Cube.Define(st, cp)
                obj.CreateSizeAttr(1.0)
            elif k == "cylinder":
                obj = UsdGeom.Cylinder.Define(st, cp)
                obj.CreateHeightAttr(2 * s[1])
                obj.CreateRadiusAttr(s[0])
                obj.CreateAxisAttr("Z")
            else:
                obj = UsdGeom.Sphere.Define(st, cp)
                obj.CreateRadiusAttr(s[0])
            obj.AddTranslateOp().Set(Gf.Vec3d(*g["pos"]))
            obj.AddOrientOp().Set(Gf.Quatf(*g["rot"]))
            if k == "box":
                obj.AddScaleOp().Set(Gf.Vec3f(*[2 * a for a in s]))
            UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
            pc = PhysxSchema.PhysxCollisionAPI.Apply(obj.GetPrim())
            pc.CreateContactOffsetAttr(0.005)
            pc.CreateRestOffsetAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(
                mat, materialPurpose="physics"
            )
        if parent:
            j = l["joint"]
            joint = UsdPhysics.RevoluteJoint.Define(st, base + "/" + j["name"])
            joint.CreateBody0Rel().SetTargets([base + "/" + parent])
            joint.CreateBody1Rel().SetTargets([path])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*l["pos"]))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
            joint.CreateLocalRot0Attr(Gf.Quatf(1.0))
            joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
            joint.CreateAxisAttr(j["axis"])
            lo, hi = j["limits"]
            joint.CreateLowerLimitAttr(lo)
            joint.CreateUpperLimitAttr(hi)
            pj = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
            pj.CreateArmatureAttr(0.003)
            pj.CreateJointFrictionAttr(0.0)
            a = PhysxSchema.JointStateAPI.Apply(joint.GetPrim(), "angular")
            a.CreatePositionAttr(math.degrees(neutral[NAMES.index(j["name"])]))
    print("GREC_BODY", len(pos), flush=True)


class Runner:
    def __init__(self, ctx, policy_name):
        self.policy_name = policy_name
        self.ctx = ctx
        self.pi = omni.physx.get_physx_simulation_interface()
        self.t = 0.0
        self.view = omni.physics.tensors.create_simulation_view("numpy")
        self.view.set_subspace_roots("/")
        self.robot = self.view.create_articulation_view("/World/Go2")
        assert self.robot.count == 1
        self.names = list(self.robot.shared_metatype.dof_names)
        print("GREC_JOINTS", self.names, flush=True)
        self.idx = [self.names.index(j) for j in NAMES]
        self.sel = np.array([0], dtype=np.int32)
        self.measure_contacts = CAPTURE_CONTACTS
        self.sensors = (
            [
                self.view.create_rigid_contact_view("/World/Go2/" + leg + "_calf")
                for leg in ["FL", "FR", "RL", "RR"]
            ]
            if CAPTURE_CONTACTS
            else []
        )
        print("GREC_SENSORS", [s.sensor_count for s in self.sensors])

    def reset(self, p, yaw):
        self.robot.set_root_transforms(
            np.array([[*p, 0, 0, math.sin(yaw / 2), math.cos(yaw / 2)]], np.float32),
            self.sel,
        )
        self.robot.set_root_velocities(np.zeros((1, 6), np.float32), self.sel)
        q = np.empty((1, 12), np.float32)
        self.policy = create_policy(self.policy_name)
        q[0, self.idx] = self.policy.q
        self.robot.set_dof_positions(q, self.sel)
        self.robot.set_dof_velocities(np.zeros_like(q), self.sel)
        self.robot.set_dof_actuation_forces(np.zeros_like(q), self.sel)

    def state(self):
        state = self.robot.get_root_transforms()[0].copy().astype(float)
        vel = self.robot.get_root_velocities()[0].copy().astype(float)
        q = self.robot.get_dof_positions()[0, self.idx].copy()
        dq = self.robot.get_dof_velocities()[0, self.idx].copy()
        r = state[[6, 3, 4, 5]]
        return state[:3], r, vel[:3], basis(r).T @ vel[3:], q, dq

    def contacts(self):
        return np.array([s.get_net_contact_forces(DT)[0, 2] for s in self.sensors])

    def step(self, cmd):
        p, r, v, w, q, dq = self.state()
        rot = basis(r)
        target = self.policy.update(rot.T @ v, w, -rot[2], cmd, q, dq)
        force = np.empty((1, 12), np.float32)
        for _ in range(DECIMATION):
            q = self.robot.get_dof_positions()[0, self.idx]
            dq = self.robot.get_dof_velocities()[0, self.idx]
            force[0, self.idx] = torque(target, q, dq, *self.policy.gains)
            self.robot.set_dof_actuation_forces(force, self.sel)
            self.pi.simulate(DT, self.t)
            self.pi.fetch_results()
            self.t += DT


def _simulate(
    route, scene, n, out, *, first_seed=1701, policy_name=DEFAULT_POLICY, speed=0.78
):
    # These trials step one CPU articulation. Extra PhysX worker dispatches
    # can cost more than the small solve. No global preference is written.
    threads = int(os.environ.get("GREC_PHYSX_THREADS", "0"))
    if threads < 0:
        raise ValueError("GREC_PHYSX_THREADS must be non-negative")
    omni.physx.get_physx_interface().set_thread_count(threads)
    print("GREC_PHYSX_THREADS", threads, flush=True)
    st = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    world = UsdGeom.Xform.Define(st, "/World").GetPrim()
    st.SetDefaultPrim(world)
    st.GetRootLayer().subLayerPaths.append(str(scene.resolve()))
    count = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in st.Traverse())
    if count < 1:
        raise ValueError("No static colliders in the exported USD")
    print("GREC_STATIC", count)
    x, y, z = ROUTES[route][:3]
    build(st, [x, y, z + 0.34], create_policy(policy_name).q)
    ctx = SimulationContext(
        physics_dt=DT,
        rendering_dt=0.02,
        stage_units_in_meters=1.0,
        device="cpu",
        backend="numpy",
        physics_prim_path="/World/PhysicsScene",
    )
    import carb

    # Training and logging read PhysX tensors, no renderer or USD writeback required.
    for key in ["updateToUsd", "updateVelocitiesToUsd", "updateForceSensorsToUsd"]:
        carb.settings.get_settings().set_bool("/physics/" + key, False)
    ctx.reset()
    sim = Runner(ctx, policy_name)
    print("GREC_DT", ctx.get_physics_dt())
    try:
        return run(
            sim,
            route,
            n,
            out,
            "Isaac Sim 5.1 / PhysX CPU",
            first_seed=first_seed,
            speed=speed,
        )
    finally:
        del sim
        ctx.stop()
        SimulationContext.clear_instance()


def simulate(
    route, scene, n, out, *, first_seed=1701, policy_name=DEFAULT_POLICY, speed=0.78
):
    try:
        return _simulate(
            route,
            scene,
            n,
            out,
            first_seed=first_seed,
            policy_name=policy_name,
            speed=speed,
        )
    finally:
        close_kit(app)
