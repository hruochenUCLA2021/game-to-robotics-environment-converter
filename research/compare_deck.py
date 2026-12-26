"""Compare a new procedural run with the individually recorded reference trials."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def load_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(row["model"], int(row["tiles"]), int(row["seed"])) for row in rows]
    required = {
        (model, n, seed)
        for model in ("flat_policy_v5", "flat_policy_v6")
        for n in (1, 6, 96, 1536)
        for seed in range(1701, 1711)
    }
    if len(rows) != len(required) or set(keys) != required:
        raise ValueError(f"Expected all 80 unique paired trials in {path}")
    return dict(zip(keys, rows, strict=True))


def check_run(folder, row):
    k = int(row["seed"]) - 1701
    group = f"{row['model']}_{row['tiles']}"
    f = folder / group / f"trial_{k:02}.npz"
    with np.load(f, allow_pickle=False) as arrays:
        trace = arrays["pose_and_commands"]
        forces = arrays["normal_loads"]
    if (
        trace.shape[1:] != (26,)
        or forces.shape != (len(trace), 4)
        or not np.isfinite(trace).all()
        or not np.isfinite(forces).all()
        or not np.allclose(trace[:, 0], np.arange(len(trace)) * 0.02, atol=1e-9, rtol=0)
        or len(trace) > 3001
        or len(trace) == 0
    ):
        raise ValueError(f"Invalid data in {f}")
    if hashlib.sha256(trace.astype("<f8").tobytes()).hexdigest() != row["pose_sha256"]:
        raise ValueError(f"Trajectory digest mismatch in {f}")
    q = trace[:, 4:8]
    upright = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2) / np.sum(q * q, axis=1)
    status = np.select(
        [
            (trace[:, 10] < 0.15) | (upright < 0.5),
            np.abs(trace[:, 9]) > 1.0,
            trace[:, 8] >= 9.1,
        ],
        ["fall", "off_route", "reached"],
        default="timeout",
    )
    if np.any(status[:-1] != "timeout") or (
        status[-1] == "timeout" and len(trace) != 3001
    ):
        raise ValueError(f"Invalid stopping time in {f}")
    early = min(1286, len(trace) - 1)
    feet = forces[100:500] > 2.0
    count = feet.sum(axis=1)
    diag = (feet[:, 0] & feet[:, 3]) | (feet[:, 1] & feet[:, 2])
    expected = {
        "early": status[early],
        "at60": status[-1],
        "t_end_s": str(round(float(trace[-1, 0]), 3)),
        "early_m": str(round(float(trace[early, 8]), 6)),
        "end_m": str(round(float(trace[-1, 8]), 6)),
        **{f"feet_{j}": str(np.sum(count == j)) for j in range(5)},
        "diagonal_two": str(np.sum((count == 2) & diag)),
    }
    for field, val in expected.items():
        if row[field] != val:
            raise ValueError(f"{f} disagrees with CSV on {field}")


def compare(reference, folder):
    ref = load_rows(reference)
    out = load_rows(folder / "trials.csv")
    diff = []
    exact = 0
    for key, a in ref.items():
        b = out[key]
        check_run(folder, b)
        exact += int(a == b)

        def metrics(r):
            t = r["first_opposition_s"]
            return r["early"], r["at60"], bool(t and float(t) <= 25.74)

        if metrics(a) != metrics(b):
            diff.append({"trial": key, "expected": metrics(a), "observed": metrics(b)})
    result = {
        "paired_trials": len(ref),
        "identical_csv_rows": exact,
        "same_outcomes_and_flags": len(ref) - len(diff),
        "differences": diff,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if compare(args.reference, args.run)["differences"]:
        raise SystemExit(1)
