"""Pinned Go2 policies shared by the two simulators. No PyTorch or pickle loading."""

import hashlib
import io
import itertools
import zipfile
from pathlib import Path

import numpy as np

from .go2 import ROOT, Policy

DEFAULT_POLICY = "symmetry"
SYMMETRY_SHA = "a1fef6a745b74a8cf00669d38a6113fe8c74a6b33a611fbfea7ced6607e2b371"
SYMMETRY_URL = (
    "https://huggingface.co/wty-yy/go2_rl_gym_data/resolve/"
    "b9cd72d5046358b4ca6840a3d795d001402e6bfc/go2_rl_robotlab/"
    "symmetry_v1_77k_0.7006_bb4a078_20260706/exported/policy.onnx"
)
FERBIN_SHA = "7a9d4c7bdb2b0287bd0f66e4b79168bf56fa6bf5e8d6ebc26654f51c3142c0fa"
FERBIN_URL = (
    "https://raw.githubusercontent.com/FERBIN12/go2-quadruped-locomotion-mujoco/"
    "211d5bff1f5ca371b1876a30d2357873fce7a65b/policy/go2_policy.onnx"
)
HIM_SHA = "d9945f85a39944aaf241a67f7d2b25a15326a0222d0e503aeb05a7f188430509"
HIM_URL = (
    "https://raw.githubusercontent.com/fan-ziqi/rl_sar/"
    "376d42c9b128f963ab08579762d5a216a976ce39/policy/go2/himloco/himloco.pt"
)
EPPL = {
    "eppl-v6": "c5eb52f4b4179e9ab6ab6edb0d69c9a93a8408c059e8a6c1bd70d9cc8dcf6f22",
    "eppl-v5": "87b7ea6f7a921eba89073c2c12e5cb26df5049769f524be6664bb289f0b84725",
}
# Float arrays in each upstream ONNX actor, sorted by parameter name.
ARRAYS = {
    "symmetry": "d46ea23e6043f40831dac5255889925b3646a2620806123722eaba1352684826",
    "ferbin": "a120fa415f392980a55380ef7c21388c39c451636fffb1938620459322cc2ab8",
    "eppl-v5": "e25af96ea14a77190c292f3bd9226acdc6211870511f5a9c231bd925b639f343",
    "eppl-v6": "71229c3d66eb5c63107f1fb651cb6099c6a7733ebd0d47eb2891d601566ab599",
}
LABELS = {
    "symmetry": "symmetry_v1_77k",
    "ferbin": "go2_policy.onnx",
    "himloco": "HIMLoco",
    "eppl-v5": "flat_policy_v5",
    "eppl-v6": "flat_policy_v6",
}
FILES = {
    "symmetry": "symmetry_v1_77k.npz",
    "ferbin": "ferbin_go2.npz",
    "himloco": "himloco.pt",
    "eppl-v6": "flat_v6.npz",
    "eppl-v5": "flat_v5.npz",
}


def read_him(path):
    """Read the known float tensors from the pinned file without executing model code."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != HIM_SHA:
        raise ValueError("Unrecognized HIMLoco checkpoint. See research.prepare_policy")
    with zipfile.ZipFile(io.BytesIO(data)) as z:

        def load(i, shape):
            a = np.frombuffer(z.read(f"policy/data/{i}"), dtype="<f4").reshape(shape)
            if not np.isfinite(a).all():
                raise ValueError("Invalid checkpoint data")
            return a

        def layers(dims, start):
            return [
                (load(start + i * 2, (b, a)), load(start + i * 2 + 1, (b,)))
                for i, (a, b) in enumerate(itertools.pairwise(dims))
            ]

        return layers([64, 512, 256, 128, 12], 0), layers([270, 128, 64, 19], 8)


def mlp(layers, x):
    x = np.asarray(x, dtype=np.float32)
    for i, (w, b) in enumerate(layers):
        x = w @ x + b
        if i < len(layers) - 1:
            x = np.maximum(0, x) + np.expm1(np.minimum(0, x))
    return x


class HimLoco:
    """Six chronological observations, newest first. Joint order is leg-major in the network."""

    def __init__(self, checkpoint):
        self.last = np.zeros(12)
        self.layers, self.estimator = read_him(checkpoint)
        self.q = np.array(
            [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5]
        )
        self.order = np.array([0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11])
        self.inverse = np.argsort(self.order)
        self.gains = 40.0, 1.0
        self.scale = np.repeat([0.125, 0.25, 0.25], 4)
        self.history = np.zeros((6, 45), dtype="f")

    def target(self, w, g, cmd, q, dq):
        rel = q - self.q
        x = np.concatenate(
            [
                cmd * [2.0, 2.0, 0.25],
                w * 0.25,
                g,
                rel[self.order],
                dq[self.order] * 0.05,
                self.last,
            ]
        )
        self.history[1:] = self.history[:-1]
        self.history[0] = x
        enc = mlp(self.estimator, self.history.ravel())
        enc[3:] /= max(np.linalg.norm(enc[3:]), 1e-12)
        self.last = mlp(self.layers, np.concatenate([x, enc]))
        return self.q + self.scale * self.last[self.inverse]

    def update(self, v, w, grav, cmd, q, dq):
        return self.target(w, grav, np.asarray(cmd), q, dq)


class FerbinPolicy(Policy):
    """Isaac Lab PPO. Body velocities and gravity, 12 joints in Isaac joint-major order."""

    def __init__(self, path):
        super().__init__(path)
        self.q = np.array(
            [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5]
        )

    def update(self, v, w, grav, cmd, q, dq):
        obs = np.concatenate([v, w, grav, cmd, q - self.q, dq, self.last])
        self.last = self.infer(obs)
        return self.q + 0.25 * self.last


class SymmetryPolicy:
    """Go2 symmetry_v1_77k. Reproduce the pinned actor's ONNX graph in NumPy.

    10 observations, oldest first *within each term*. Each expert consumes
    256 backbone outputs and contributes a 32-vector to a softmax mixture.
    """

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            p = {k: data[k] for k in data.files}
        checksum = hashlib.sha256(
            b"".join(p[k].tobytes() for k in sorted(p))
        ).hexdigest()
        if checksum != ARRAYS["symmetry"] or any(
            t.dtype != np.float32 for t in p.values()
        ):
            raise ValueError(
                "Unexpected symmetry parameters. Run python -m research.prepare_policy --download-symmetry"
            )

        def network(prefix, dims):
            layers = []
            for i, (a, b) in enumerate(itertools.pairwise(dims)):
                key = prefix + ".network." + str(i * 2)
                w, bias = p[key + ".weight"], p[key + ".bias"]
                if w.shape != (b, a) or bias.shape != (b,):
                    raise ValueError("Invalid symmetry network shape")
                layers.append((w, bias))
            return layers

        prefix = "student_moe_encoder.moe."
        self.gate = network(prefix + "gating_network.0", (450, 512, 256, 256, 8))
        self.backbone = network(prefix + "experts.backbone", (450, 512, 256, 2048))
        self.actor = network("actor", (77, 512, 256, 128, 12))
        self.kernels = p[prefix + "experts.experts.weight"].reshape(8, 32, 256)
        self.bias = p[prefix + "experts.experts.bias"].reshape(8, 32)
        self.q = np.array(
            [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5]
        )
        self.gains = (20.0, 0.5)
        self.order = np.array([0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11])
        self.inverse = np.argsort(self.order)
        self.last = np.zeros(12, dtype=np.float32)
        self.history = np.zeros((10, 45), dtype=np.float32)
        self.first = True

    def infer(self, obs):
        logits = mlp(self.gate, obs)
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        output = mlp(self.backbone, obs)
        output = np.maximum(0, output) + np.expm1(np.minimum(0, output))
        experts = (self.kernels @ output.reshape(8, 256, 1))[:, :, 0] + self.bias
        enc = (prob[:, None] * experts).sum(axis=0)
        enc /= max(np.linalg.norm(enc), 1e-12)
        newest = np.concatenate(
            (
                obs[27:30],
                obs[57:60],
                obs[87:90],
                obs[198:210],
                obs[318:330],
                obs[438:450],
            )
        )
        return mlp(self.actor, np.concatenate((enc, newest)))

    def observe(self, w, grav, cmd, q, dq):
        sample = np.concatenate(
            (
                w * 0.25,
                grav,
                cmd,
                (q - self.q)[self.order],
                dq[self.order] * 0.05,
                self.last,
            )
        )
        if self.first:
            self.history[:] = sample
            self.first = False
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = sample
        return np.concatenate(
            [
                self.history[:, a:b].ravel()
                for a, b in ((0, 3), (3, 6), (6, 9), (9, 21), (21, 33), (33, 45))
            ]
        )

    def update(self, v, w, grav, cmd, q, dq):
        # This actor has no direct access to linear velocity, route or terrain.
        self.last = self.infer(self.observe(w, grav, cmd, q, dq))
        return self.q + 0.25 * self.last[self.inverse]


def create_policy(name, folder=None):
    if name not in FILES:
        raise ValueError(f"Unknown Go2 policy {name}")
    path = (ROOT / "results/go2" if folder is None else Path(folder)) / FILES[name]
    if not path.is_file():
        how = f" --download-{name}" if name not in EPPL else ""
        raise ValueError(
            f"Missing {path.name}. Run python -m research.prepare_policy{how}"
        )
    if name == "symmetry":
        return SymmetryPolicy(path)
    if name == "himloco":
        return HimLoco(path)
    actor = FerbinPolicy(path) if name == "ferbin" else Policy(path)
    params = [t for w, b in actor.layers for t in (b, w)]
    dims = (48, 512, 256, 128, 12) if name == "ferbin" else (45, 128, 128, 128, 12)
    if any(
        w.shape != (dout, din) or b.shape != (dout,)
        for (w, b), (din, dout) in zip(actor.layers, itertools.pairwise(dims))
    ):
        raise ValueError(f"Unexpected layer dimensions for {name}")
    if (
        any(a.dtype != np.float32 for a in params)
        or hashlib.sha256(b"".join(a.tobytes() for a in params)).hexdigest()
        != ARRAYS[name]
    ):
        raise ValueError(
            f"Unexpected {name} parameters. Run python -m research.prepare_policy"
        )
    return actor


def provenance(name, policy):
    return dict(
        id=name,
        name=LABELS[name],
        source={
            "symmetry": "wty-yy/go2_rl_gym_data",
            "himloco": "fan-ziqi/rl_sar",
            "ferbin": "FERBIN12/go2-quadruped-locomotion-mujoco",
        }.get(name, "eppl-erau-db/go2_rl_ws"),
        source_sha256={
            "symmetry": SYMMETRY_SHA,
            "himloco": HIM_SHA,
            "ferbin": FERBIN_SHA,
            **EPPL,
        }[name],
        observation_size={"symmetry": 450, "himloco": 270, "ferbin": 48}.get(name, 45),
        neutral_joint_rad=policy.q.tolist(),
        kp=policy.gains[0],
        kd=policy.gains[1],
        control_hz=50,
        torque_limit_Nm=23.5,
        velocity_limit_rad_s=30.0,
    )
