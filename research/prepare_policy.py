"""Prepare verified, simulation-only Go2 weights for both Python environments."""

import argparse
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from grec.go2 import ROOT
from grec.locomotion import (
    EPPL,
    FERBIN_SHA,
    FERBIN_URL,
    FILES,
    HIM_SHA,
    HIM_URL,
    SYMMETRY_SHA,
    SYMMETRY_URL,
    create_policy,
)


def install_him(out, data):
    """Only save the known checkpoint. Never unpickle a downloaded object."""
    if hashlib.sha256(data).hexdigest() != HIM_SHA:
        raise ValueError("Unexpected HIMLoco checkpoint")
    path = out / FILES["himloco"]
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    create_policy("himloco", out)
    print(path, HIM_SHA)


def compare_onnx(actor, data, width):
    """Verify the numerical port before accepting the checkpoint for Kit."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    xname = session.get_inputs()[0].name
    worst = 0.0
    rng = np.random.default_rng(1701)
    for sample in rng.normal(size=(128, width)).astype(np.float32):
        expected = session.run(None, {xname: sample[None]})[0]
        actual = actor.infer(sample)
        if (
            expected.shape != (1, 12)
            or not np.isfinite(actual).all()
            or not np.isfinite(expected).all()
        ):
            raise ValueError("Invalid actor outputs")
        worst = max(worst, float(np.max(abs(actual - expected[0]))))
    if worst >= 1.0e-4:
        raise ValueError(f"Numerical actor differs from upstream ONNX by {worst}")
    print(f"128 actor evaluations, max abs error {worst:.8g}")
    return worst


def verify_and_install(out, name, data, width, weights):
    """Check numerical outputs before exposing new weights to any trial."""
    path = out / FILES[name]
    if path.exists():
        compare_onnx(create_policy(name, out), data, width)
        return
    with TemporaryDirectory(dir=out) as scratch:
        trial = Path(scratch) / FILES[name]
        np.savez(trial, **weights)
        compare_onnx(create_policy(name, Path(scratch)), data, width)
        # Publish atomically. Never replace a file created by a concurrent run.
        path.hardlink_to(trial)
    create_policy(name, out)


def install_symmetry(out, data):
    import onnx

    if hashlib.sha256(data).hexdigest() != SYMMETRY_SHA:
        raise ValueError("Unexpected Go2 symmetry checkpoint")
    policy = onnx.load_from_string(data)
    weights = {t.name: onnx.numpy_helper.to_array(t) for t in policy.graph.initializer}
    verify_and_install(out, "symmetry", data, 450, weights)
    print(out / FILES["symmetry"], SYMMETRY_SHA)


def install_ferbin(out, data):
    import onnx

    if hashlib.sha256(data).hexdigest() != FERBIN_SHA:
        raise ValueError("Unexpected FERBIN12 checkpoint")
    model = onnx.load_from_string(data)
    if [n.op_type for n in model.graph.node] != ["Gemm", "Elu"] * 3 + ["Gemm"]:
        raise ValueError("Unexpected FERBIN12 network layout")
    weights = {
        "actor." + t.name: onnx.numpy_helper.to_array(t)
        for t in model.graph.initializer
    }
    verify_and_install(out, "ferbin", data, 48, weights)
    print(out / FILES["ferbin"], FERBIN_SHA)


def prepare_eppl(out):
    import onnx

    src = ROOT / "references/repos/go2_rl_ws/src/unitree_ros2_python/share/models"
    for key, digest in EPPL.items():
        file = src / f"flat_policy_{key[-2:]}.onnx"
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected EPPL checkpoint for {key}")
        model = onnx.load(file, load_external_data=False)
        if [n.op_type for n in model.graph.node] != ["Gemm", "Elu"] * 3 + ["Gemm"]:
            raise ValueError(f"Unexpected network layout for {key}")
        path = out / FILES[key]
        if not path.exists():
            weights = {
                t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer
            }
            buf = io.BytesIO()
            np.savez(buf, **weights)
            with path.open("xb") as f:
                f.write(buf.getvalue())
        create_policy(key, out)
        print(file, digest)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="No options prepares both historical EPPL actors from local files.",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--symmetry",
        type=Path,
        help="Local policy.onnx for the pinned symmetry_v1_77k checkpoint",
    )
    group.add_argument(
        "--download-symmetry",
        action="store_true",
        help="Fetch the default Go2 locomotion policy",
    )
    group.add_argument(
        "--ferbin", type=Path, help="Path to FERBIN12's pinned go2_policy.onnx"
    )
    group.add_argument(
        "--download-ferbin",
        action="store_true",
        help="Download the optional FERBIN12 Go2 actor",
    )
    group.add_argument(
        "--himloco", type=Path, help="Path to rl_sar's pinned Go2 himloco.pt"
    )
    group.add_argument(
        "--download-himloco",
        action="store_true",
        help="Fetch just the pinned Go2 checkpoint from rl_sar",
    )
    args = p.parse_args()
    out = ROOT / "results/go2"
    out.mkdir(parents=True, exist_ok=True)
    if args.symmetry:
        install_symmetry(out, args.symmetry.read_bytes())
    elif args.download_symmetry:
        if (out / FILES["symmetry"]).exists():
            create_policy("symmetry", out)
            print("Already verified", SYMMETRY_SHA)
        else:
            with urlopen(SYMMETRY_URL, timeout=60) as response:
                install_symmetry(out, response.read(7_000_000))
    elif args.ferbin:
        install_ferbin(out, args.ferbin.read_bytes())
    elif args.download_ferbin:
        if (out / FILES["ferbin"]).exists():
            create_policy("ferbin", out)
            print("Already verified", FERBIN_SHA)
        else:
            with urlopen(FERBIN_URL, timeout=45) as response:
                install_ferbin(out, response.read(2_000_000))
    elif args.himloco:
        install_him(out, args.himloco.read_bytes())
    elif args.download_himloco:
        if (out / FILES["himloco"]).exists():
            create_policy("himloco", out)
            print("Already verified", HIM_SHA)
        else:
            with urlopen(HIM_URL, timeout=45) as response:
                install_him(out, response.read(2_000_000))
    else:
        prepare_eppl(out)


if __name__ == "__main__":
    main()
