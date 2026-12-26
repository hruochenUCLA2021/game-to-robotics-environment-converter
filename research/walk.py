"""Run the fixed v5 Go2 policy on a checked straight route from a GREC export."""

import argparse
import json
from pathlib import Path
import sys

from grec.go2 import ROOT
from grec.trials import load_route, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model", type=Path, help="Exported model folder with a checked route"
    )
    p.add_argument("--out", type=Path, required=True, help="New trial folder")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--backend", choices=["mujoco", "isaac"], default="mujoco")
    a = p.parse_args()
    if a.trials < 1:
        p.error("--trials must be positive")
    if a.out.exists():
        p.error("Choose a new output folder")
    scene = "scene.xml" if a.backend == "mujoco" else "scene.usdc"
    for name in [scene, "audit.json", "route.json", "route_check.json"]:
        if not (a.model / name).is_file():
            p.error(
                f"Missing {name}. Export a scene with a route that passes the checks."
            )
    if not json.loads((a.model / "audit.json").read_text()).get("serialization_ok"):
        p.error("The exported model failed its reload check")
    if not json.loads((a.model / "route_check.json").read_text()).get("eligible"):
        p.error("The route failed the geometry checks")
    if not (ROOT / "results/go2/flat_v5.npz").is_file():
        p.error("Run python -m research.prepare_policy first")
    route = "exported"
    load_route(route, a.model)
    a.out.mkdir(parents=True, exist_ok=False)
    if a.backend == "mujoco":
        from grec.contacts import Monitor
        from research.mj_walk import MJRunner, robot_model

        sim = MJRunner(robot_model(a.model / scene))
        sim.monitor = Monitor(sim)
        rows = run(sim, route, a.trials, a.out, "MuJoCo")
    else:
        if not (ROOT / "results/go2/links.json").is_file():
            p.error(
                "Run python -m research.robot_spec in the converter environment first"
            )
        # Kit must receive its own command line, without our CLI arguments.
        sys.argv = sys.argv[:1]
        from research.isaac_runner import simulate

        rows = simulate(route, a.model / scene, a.trials, a.out)
    reached = sum(row["status"] == "reached" for row in rows)
    print(f"{a.backend}: reached {reached}/{len(rows)}. See {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
