# Game-to-Robotics Environment Converter

Turn a Godot 4 game level into a robot simulation in **MuJoCo** or **Isaac Sim**.

**Go2 in Sponza · Full walk · 1:36.72** &nbsp; [Download 1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-sponza-tour.mp4) · [Route map](evidence/sponza-tour.png) · [Offline player](media/README.md#follow-the-robot-on-the-map)

<picture>
  <source type="image/avif" srcset="media/go2-sponza-full.avif">
  <img src="media/go2-sponza-compact.webp" width="896" alt="A Unitree Go2 walks through the Sponza courtyard, follows both side arcades and returns to the courtyard in one take.">
</picture>

The full 96.72 s walk plays once here. Reload to replay, or use the MP4 to pause and seek.

Go2 travels **62.05 m** in one continuous take. MuJoCo simulates the contacts and a learned controller drives the legs. Godot renders the recorded motion in the original scene. [Reproduce this walk](media/README.md#run-the-physics-again).

**Ruochen Hou** · [Cite v0.1.0](CITATION.cff) · [中文指南](CONVERTER.zh.md) · [Experiment data](evidence/trials.csv)

## What the converter does

Export **MJCF** and **OpenUSD Physics** from one scene snapshot. Trace colliders back to source nodes, check a proposed route, then run a robot policy on the exported model.

- [Convert a Godot scene](#convert-the-included-godot-scene) using the included fixture or a trusted project.
- [Walk a Go2 through a doorway](#walk-the-doorway-with-go2) with the same controller in both simulators.
- [Compare 80 flat-deck trials](#how-collision-partitions-affect-walking) to see how internal collision boundaries can change locomotion.

## Convert the included Godot scene

The reference system uses Linux x86-64, Python 3.12 and Godot 4.7 stable. Run the commands from this repository's root. The checked-out files can be verified with `sha256sum -c SHA256SUMS` before making changes. Set `GODOT_BIN` to your executable. The doorway fixture is included. No third-party maps or policy weights are needed for conversion.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export GODOT_BIN=/absolute/path/to/godot
source scripts/env.sh
scripts/godot.sh --path tests/fixture --import
python -m grec --project tests/fixture --scene res://metric.tscn \
    --mode primitive-repair --route -1.9 0 0 0 3.8 --out example
python -m grec.audit example/model
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
```

The reload audit should report 13 shapes. Open `example/model/scene.xml` in MuJoCo or `example/model/scene.usdc` in a USD physics client. The reference run found no blocked samples along the 0.60 m wide corridor, using 1,989 positions. The conversion also writes a traceable `shapes.json`, a geometry report, a reload audit and the route measurements.

### Use an existing level

Only open trusted copies. Godot project imports, plugins and runtime scripts can execute code on your machine. Give each run a fresh output path.

```bash
project=/absolute/path/to/your-project
scripts/godot.sh --path "$project" --import
python -m grec --project "$project" --scene res://level.tscn \
    --out results/level --visuals --suggest-route
python -m grec.audit results/level/model
```

The default input is enabled static collision geometry on layer 1. Use `--layer` for a different bitmask, `--frames` to sample a running procedural scene, or `--roi` to crop a large area. Coordinates are in metres with Z up. Godot (x, y, z) maps to (x, −z, y). A manual `--route` specifies start X, start Y, ground Z, heading in degrees and distance in metres.

| Component | Purpose |
|---|---|
| [Scene extraction](grec/extract.gd) | Collect node transforms, mesh buffers and collision shapes in Godot. |
| [Geometry conversion](grec/convert.py) | Export static primitives and decomposed shapes to the two simulation formats. |
| [Reload audit](grec/audit.py) | Compare saved shapes, dimensions and transforms with their source records. |
| [Route checks](grec/route.py) | Sample body clearance, visual surfaces and MJCF support along a straight route. |
| [Rectangle merging](grec/merge.py) | Combine compatible coplanar boxes only when they cover a solid rectangle. |

If the geometry checks pass, the output includes `model/route.json`. Inspect the route before running it. A long open line can lie outside the intended play area. Complex shaders, arbitrary game scripts, automatic joint inference and general multilevel reconstruction are outside this release.

## Walk the doorway with Go2

The motion tests need separately obtained upstream models. Review their terms first. The [acquisition script](scripts/get_deck_inputs.sh) uses Git sparse checkout at fixed revisions. Skip that step if you already have the [required files](#model-sources). The default controller is an existing flat-ground reinforcement learning policy.

```bash
source scripts/env.sh
bash scripts/get_deck_inputs.sh
python -m research.prepare_policy
python -m research.walk example/model --out results/door-mujoco
```

For the optional Isaac Sim run, configure a separate Isaac Sim 5.1 Python environment first. Generate link data in the converter environment. Set `ISAAC_PYTHON` to the interpreter in the environment where Isaac Sim is already installed and configured. The launcher uses CPU PhysX and a headless Kit session. The reference machine has an NVIDIA GPU.

```bash
python -m research.robot_spec
export ISAAC_PYTHON=/absolute/path/to/isaac-environment/bin/python
scripts/walk_isaac.sh example/model results/door-isaac
```

The two runs use the same 3.8 m path, v5 checkpoint, heading correction and ten starting perturbations (seeds 1701–1710). Each output folder contains a summary and per-trial CSV logs. To test another exported level, replace `example/model` with its checked model directory.

| Doorway result | Reached | Median simulated time |
|---|---:|---:|
| MuJoCo 3.9.0 | 10/10 | 6.16 s |
| Isaac Sim 5.1, CPU PhysX | 10/10 | 5.24 s |

[Doorway measurements](evidence/doorway.csv) include elapsed time, forward distance, maximum lateral deviation and minimum base height. Matching arrival counts can coexist with different timing and contacts. The controller uses simulator pose feedback to stay on the line. These runs test one route under specific actuator assumptions.

## How collision partitions affect walking

![Go2 arrival times on four partitions of a flat deck. Nine v5 runs missed the original cutoff on 1,536 boxes. Under v6 all ten arrived on time.](evidence/trials.png)

A simulated Unitree Go2 followed a 9.1 m straight route across a 12 m × 8 m flat deck. The surface was a single box or a partition of the same volume into adjoining boxes. For each partition and policy we replayed the same ten initial lateral and yaw perturbations. Each cell counts runs out of ten in MuJoCo 3.9.0. The first cutoff is the last sampled decision at 25.72 s in the original nominal 25.75 s protocol. The 60 s cutoff and the v6 checkpoint were added after observing the v5 results.

| Boxes | v5 by original cutoff | v5 by 60 s | v5 flagged early | v6 by original cutoff | v6 by 60 s | v6 flagged early |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 10 | 0 | 10 | 10 | 0 |
| 6 | 10 | 10 | 3 | 10 | 10 | 0 |
| 96 | 8 | 10 | 3 | 10 | 10 | 0 |
| 1,536 | 1 | 9 | 10 | 10 | 10 | 0 |

All nine early v5 misses in the densest condition were timeouts. Eight reached the goal during the extension. One had covered 8.92 m by 60 s. The v5 controller took 13.88 s on the single box (median over ten runs). Under v6 the median was 12.88 s on one box and 13.00 s on 1,536 boxes. The size of the observed slowdown depends on the checkpoint. The data support testing the controller, contact geometry and task deadline together.

During the original window a run was flagged if a single foot had two simultaneous normal forces each greater than ten robot weights with the normals' dot product below −0.95. This diagnostic is computed at 200 Hz. A run can finish and still trigger it. These forces are solver outputs and the threshold is a screening heuristic. Neither the reported counts nor the threshold predict hardware performance.

### Reproduction scope

The full version of this experiment started in an adapted [Brackeys Godot level](https://github.com/Brackeys/3d-game-in-godot) with a reconstructed deck. The four partitions are controlled interventions. The example here rebuilds just the deck with analytic boxes. On the reference machine its 80 runs matched all recorded poses, commands, joint angles and sampled foot loads from the full scene. This comparison concerns one route and two checkpoints from the same project. It uses ten initial conditions per configuration, with no retraining. The CSV gives the per-run values. The raw third-party level and the full-scene simulator runs are excluded from this package.

### Model sources

The CPU-only deck study needs NumPy, SciPy, MuJoCo, ONNX and ONNX Runtime from the pinned requirements. It does not use Godot or Isaac Sim. Place the following upstream files under `references/repos` after reviewing their terms. No Git submodules or ROS installation are needed.

- [MuJoCo Menagerie, Unitree Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2) at `mujoco_menagerie/unitree_go2/`, including `go2.xml` and `assets/`.
- [Go2 policies from Embry-Riddle’s Engineering Physics Propulsion Laboratory (EPPL)](https://github.com/eppl-erau-db/go2_rl_ws/tree/146a64d9cec414ead91775fe2d43c722edc7c649/src/unitree_ros2_python/share/models) at `go2_rl_ws/src/unitree_ros2_python/share/models/`, including `flat_policy_v5.onnx` and `flat_policy_v6.onnx`.

The [Sponza tour](media/README.md) uses a separate [HIMLoco checkpoint from rl_sar](https://github.com/fan-ziqi/rl_sar/tree/376d42c9b128f963ab08579762d5a216a976ce39/policy/go2/himloco). Both projects provide third-party controllers for Go2.

The benchmark checks the XML and both ONNX files against their SHA-256 digests and compares each NumPy actor with 128 ONNX Runtime evaluations.

### Reproduce the 80 trials

Run the acquisition and policy preparation steps under [Walk the doorway with Go2](#walk-the-doorway-with-go2) first. You can skip the doorway simulation. The deck uses the same inputs and rebuilds four surfaces procedurally.

```bash
source scripts/env.sh
python -m research.deck_benchmark --out results/my-deck
python -m research.compare_deck evidence/trials.csv results/my-deck
```

The comparison checks the paired conditions, task outcomes and contact flags. It reports how many complete CSV rows match the reference exactly. Run `python -m research.plot_trials` to regenerate the figure from the committed table. Floating-point trajectories may diverge on other machines. Keep the comparison report along with any rerun. The experiment writes an XML model, per-trial arrays, a CSV and a JSON summary. Times are simulated seconds and distances are metres.

### Controller and measurements

The [upstream project](https://github.com/eppl-erau-db/go2_rl_ws#policy-information) reports reinforcement learning in Isaac Lab. Both checkpoint names indicate flat locomotion. The [deployment source](https://github.com/eppl-erau-db/go2_rl_ws/blob/146a64d9cec414ead91775fe2d43c722edc7c649/src/unitree_ros2_python/unitree_ros2_python/go2_rl_actions_onnx.py#L72-L79) loads v5 while cautioning against its pronking gait. We could not verify the full training curriculum. We use both as probes in simulation only.

A 50 Hz feedback network takes angular velocity, projected gravity, velocity commands, joint offsets, joint velocities and previous actions. Its 12 outputs set scaled joint position targets for a 200 Hz PD loop. A separate ground-truth heading and cross-track controller supplies the velocity command with forward speed 0.78 m/s. The actuator port uses gains 25 and 0.5, a velocity-dependent torque cap up to 23.5 N·m, armature 0.003, zero joint damping and friction loss, and disabled self-collisions. There is no camera or terrain height scan in the actor input.

In the CSV, `early` and `at60` refer to the two time limits. `feet_0` through `feet_4` count the 400 control samples between 2 s inclusive and 10 s exclusive with that many feet above 2 N in summed normal force. `diagonal_two` counts the subset with exactly two diagonally opposite feet above threshold. `pose_sha256` covers the full little-endian float64 trajectory excluding the loads. Each row describes a single simulated trial.

## Prior work and limits of the claim

[Ozuba's Godot plugin](https://github.com/Ozuba/godot-mujoco/blob/0f26a5804517403c6587c24f4b2381163ba37f8b/docs/classes/class_mujocoworld.rst#L1226-L1233) already saves a compiled MuJoCo world, including [shared Godot collision shapes](https://github.com/Ozuba/godot-mujoco/blob/0f26a5804517403c6587c24f4b2381163ba37f8b/docs/tutorials/godot_interaction.rst#L8-L34). [Godot's Jolt guide](https://docs.godotengine.org/en/stable/tutorials/physics/using_jolt_physics.html) also documents internal edge effects in physics. Our question is how to trace and repair conversion errors that change a robot task when reusing existing levels. This early release demonstrates a static export path and one reproducible, policy-sensitive contact case. Generalization across games, robots, and policies remains open.

## Cite the software

Ruochen Hou (2026). *Game-to-Robotics Environment Converter* (v0.1.0) [Computer software]. [GitHub version v0.1.0](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/tree/v0.1.0).

Use [CITATION.cff](CITATION.cff) for machine-readable citation metadata. Third-party maps, robot meshes, weights, Godot and Isaac Sim are obtained separately and retain their own terms. This version does not specify a software license.
