"""CPU-only policy interface. Units are metres, radians and seconds. Simulation only."""

from pathlib import Path
import numpy as np

NAMES = [
    f"{leg}_{joint}_joint"
    for joint in ["hip", "thigh", "calf"]
    for leg in ["FL", "FR", "RL", "RR"]
]
Q0 = np.repeat([0.0, 1.1, -1.8], 4)
ROOT = Path(__file__).resolve().parents[1]
DT = 0.005
DECIMATION = 4


class Policy:
    """Legacy EPPL actor. The historical deck experiment uses v5 explicitly."""

    def __init__(self, path):
        self.gains = (25.0, 0.5)
        self.q = Q0.copy()
        with np.load(path, allow_pickle=False) as weights:
            self.layers = [
                (weights[f"actor.{i}.weight"], weights[f"actor.{i}.bias"])
                for i in range(0, 8, 2)
            ]
        self.last = np.zeros(12)

    def infer(self, x):
        x = np.asarray(x, np.float32)
        for k, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if k < 3:
                neg = x < 0
                x[neg] = np.expm1(x[neg])
        return x

    def update(self, v, w, grav, cmd, q, dq):
        self.last = self.infer(np.concatenate([w, grav, cmd, q - Q0, dq, self.last]))
        return Q0 + 0.25 * self.last


def torque(target, q, dq, kp=25.0, kd=0.5):
    nominal = kp * (target - q) - kd * dq
    return np.clip(
        nominal, 23.5 * np.clip(-1 - dq / 30, -1, 0), 23.5 * np.clip(1 - dq / 30, 0, 1)
    )


def check_actor():
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    model = ort.InferenceSession(
        str(
            ROOT
            / "references/repos/go2_rl_ws/src/unitree_ros2_python/share/models/flat_policy_v5.onnx"
        ),
        o,
        providers=["CPUExecutionProvider"],
    )
    actor = Policy(ROOT / "results/go2/flat_v5.npz")
    rng = np.random.default_rng(1701)
    errs = []
    for i in range(128):
        x = rng.normal(size=45).astype("f")
        y = model.run(None, {model.get_inputs()[0].name: x[None]})[0][0]
        errs.append(np.max(np.abs(actor.infer(x) - y)))
    print("max abs error", max(errs))
    assert max(errs) < 1e-4


if __name__ == "__main__":
    check_actor()
