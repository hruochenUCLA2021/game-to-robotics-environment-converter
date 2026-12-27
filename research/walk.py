"""Run a pinned Go2 policy on a checked straight route from a GREC export."""

import argparse
import json
import sys
from pathlib import Path

from grec.go2 import ROOT
from grec.locomotion import DEFAULT_POLICY, FILES, create_policy, provenance
from grec.trials import load_route, run
from grec.verification import verified_input


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model", type=Path, help="Exported model folder with a checked route"
    )
    p.add_argument("--out", type=Path, required=True, help="New trial folder")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument(
        "--policy",
        choices=list(FILES),
        default=DEFAULT_POLICY,
        help="Go2 actor. Go2 symmetry_v1_77k is the default. eppl-v5 reproduces the synchronized jumping baseline.",
    )
    p.add_argument(
        "--speed",
        type=float,
        default=0.78,
        help="Forward speed command in m/s (0.35–1.0)",
    )
    p.add_argument(
        "--first-seed",
        type=int,
        default=1701,
        help="First initial-state seed. Each subsequent trial increments it by one.",
    )
    p.add_argument("--backend", choices=["mujoco", "isaac"], default="mujoco")
    p.add_argument(
        "--foot-contact",
        choices=["default", "firm"],
        default="default",
        help="MuJoCo only. The optional firm Go2 feet can increase peak forces. "
        "Keep the default for paired simulator comparisons.",
    )
    p.add_argument(
        "--visuals",
        action="store_true",
        help="Load the verified presentation model with the same physics.",
    )
    a = p.parse_args()
    if a.backend != "mujoco" and a.foot_contact != "default":
        p.error("--foot-contact firm requires the MuJoCo backend")
    if not 0.35 <= a.speed <= 1.0:
        p.error("--speed must be in [0.35, 1.0] m/s")
    if a.trials < 1:
        p.error("--trials must be positive")
    if a.first_seed < 0:
        p.error("--first-seed must be nonnegative")
    if a.out.exists():
        p.error("Choose a new output folder")
    scene = "scene.xml" if a.backend == "mujoco" else "scene.usdc"
    if a.visuals:
        scene = "with_visuals.xml" if a.backend == "mujoco" else "with_visuals.usda"
    for name in [scene, "audit.json", "route.json", "route_check.json"]:
        if not (a.model / name).is_file():
            p.error(
                f"Missing {name}. Export a scene with a route that passes the checks."
            )
    try:
        digests = verified_input(a.model, require_route=True, require_visuals=a.visuals)
    except (KeyError, OSError, ValueError) as exc:
        p.error(str(exc))
    try:
        policy = provenance(a.policy, create_policy(a.policy))
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))
    if a.policy == "eppl-v5":
        print("GREC_GAIT_REVIEW EPPL v5 is a historical synchronized jumping baseline.")
    if a.backend == "isaac" and not (ROOT / "results/go2/links.json").is_file():
        p.error("Run python -m research.robot_spec in the converter environment first")
    route = "exported"
    load_route(route, a.model)
    task = json.loads((a.model / "route_check.json").read_text()).get("area_task")
    reset = None
    if task:
        from grec.area_route import check_reset
        from grec.trials import ROUTES

        try:
            reset = check_reset(a.model, task, ROUTES[route])
        except (KeyError, OSError, ValueError) as exc:
            p.error(str(exc))
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "input.json").write_text(
        json.dumps(
            dict(
                model_sha256=digests,
                scene=scene,
                backend=a.backend,
                visuals=a.visuals,
                requested_trials=a.trials,
                first_seed=a.first_seed,
                policy=policy,
                speed_mps=a.speed,
                **({"area_task": task} if task else {}),
                **({"reset_radius_m": reset} if reset is not None else {}),
            ),
            indent=2,
        )
        + "\n"
    )
    if a.backend == "mujoco":
        from grec.contacts import Monitor, configure_feet
        from research.mj_walk import MJRunner, robot_model

        sim = MJRunner(robot_model(a.model / scene), policy_name=a.policy)
        contact = configure_feet(sim.m, a.foot_contact)
        (a.out / "foot_contact.json").write_text(json.dumps(contact, indent=2) + "\n")
        sim.monitor = Monitor(sim)
        rows = run(
            sim,
            route,
            a.trials,
            a.out,
            "MuJoCo",
            first_seed=a.first_seed,
            speed=a.speed,
        )
        flagged = [r for r in rows if r["diagnostic"]["downward_steps"]]
        if flagged:
            print(
                f"GREC_CONTACT_REVIEW {len(flagged)}/{len(rows)} trials with "
                "downward foot contact normals above 2 N. Check first_downward "
                "in summary.json, thin floors and overhead clearance."
            )
        peaks = sum(r["diagnostic"]["steps_over_10BW"] > 0 for r in rows)
        opposed = sum(r["diagnostic"]["opposed_steps"] > 0 for r in rows)
        if peaks:
            print(
                f"GREC_CONTACT_REVIEW {peaks}/{len(rows)} trials have a normal "
                f"force above 10 body weights. {opposed} have opposing contacts. "
                "Inspect first_contact_pair and geometry seams even for successful arrivals."
            )
    else:
        # Kit must receive its own command line, without our CLI arguments.
        sys.argv = sys.argv[:1]
        from research.isaac_runner import simulate

        rows = simulate(
            route,
            a.model / scene,
            a.trials,
            a.out,
            first_seed=a.first_seed,
            policy_name=a.policy,
            speed=a.speed,
        )
    verified_input(a.model, require_route=True, require_visuals=a.visuals)
    flagged = [row["seed"] for row in rows if row["gait"].get("review")]
    if flagged:
        print(
            f"GREC_GAIT_REVIEW Inspect per-leg loads for seeds {flagged}. Arrival does not establish a normal gait."
        )
    reached = sum(row["status"] == "reached" for row in rows)
    print(f"{a.backend}: reached {reached}/{len(rows)}. See {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
