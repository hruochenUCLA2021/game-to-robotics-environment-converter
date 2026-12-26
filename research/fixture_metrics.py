"""Functional measurements on a scene with analytically known free space and surfaces."""

import numpy as np
from pathlib import Path
import mujoco as mj
from grec.scene import Snapshot, write_json
from grec.convert import convert, export
from grec.primitives import proposed

BASE = Path("results/fixture")


def metrics(model):
    d = mj.MjData(model)
    mj.mj_forward(model, d)

    def ray(p, v):
        return mj.mj_ray(
            model,
            d,
            np.array(p, float),
            np.array(v, float),
            None,
            1,
            -1,
            np.empty(1, np.int32),
        )

    def height(x, y):
        return 4 - ray([x, y, 4.0], [0, 0, -1])

    ys = np.linspace(-0.995, 0.995, 200)
    free = [ray([-1.5, y, 0.25], [1, 0, 0]) for y in ys]
    gap = 0.01 * sum(x < 0 or x > 3 for x in free)
    x = np.arange(0.025, 1.6, 0.05)
    heights = np.array([height(-4 + k, -3) for k in x])
    steps = np.ceil(x / 0.4) * 0.1
    slope = np.array([height(-4 + k, 3) for k in x])
    result = dict(
        gap_m=gap,
        step_mae_mm=float(np.mean(abs(heights - steps)) * 1000),
        step_max_mm=float(np.max(abs(heights - steps)) * 1000),
        slope_max_mm=float(np.max(abs(slope - x * 0.25)) * 1000),
        cylinder_m=height(3, -3),
        boundary_m=height(2.5, 3),
        nested_m=height(-2, 6),
        scaled_m=height(4, 5),
        disabled_m=height(-1, 0),
        profile_m=heights,
        expected_m=steps,
        x_m=x,
    )
    return result


if __name__ == "__main__":
    snap = Snapshot(BASE / "source")
    summary = {}
    for name in ["hull", "components", "repair", "coacd"]:
        gs, rep = proposed(snap) if name == "repair" else convert(snap, mode=name)
        export(gs, BASE / name, rep)
        r = metrics(mj.MjModel.from_xml_path(str(BASE / name / "scene.xml")))
        summary[name] = r
        print(
            name,
            {key: round(float(v), 4) for key, v in r.items() if np.isscalar(v)},
            flush=True,
        )
        write_json(BASE / "metrics.json", summary)
