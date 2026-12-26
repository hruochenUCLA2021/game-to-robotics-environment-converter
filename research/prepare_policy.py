"""Prepare the fixed numerical ONNX actor in a format both Python environments read."""

from pathlib import Path
import numpy as np
import onnx
import hashlib

file = Path(
    "references/repos/go2_rl_ws/src/unitree_ros2_python/share/models/flat_policy_v5.onnx"
)
model = onnx.load(file, load_external_data=False)
assert [n.op_type for n in model.graph.node] == ["Gemm", "Elu"] * 3 + ["Gemm"]
weights = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
out = Path("results/go2")
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "flat_v5.npz", **weights)
print(file, hashlib.sha256(file.read_bytes()).hexdigest())
