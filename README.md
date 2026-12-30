# Game-to-Robotics Environment Converter

Turn game levels into **MuJoCo** and **Isaac Sim** environments and test them with a walking robot.

**CDMX Eagle · Canal walk · 1:19.34** &nbsp; [1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-cdmx.mp4) · [How the city was converted](CDMX.md)

<picture>
  <source type="image/avif" srcset="media/go2-cdmx.avif">
  <img src="media/go2-cdmx.webp" width="896" alt="A Unitree Go2 walks along a sunlit canal in CDMX Eagle, passing pottery, trees and a landing.">
</picture>

Go2 walks **58.8 m** beside the canal. Isaac Sim computes the motion on a converted street. The original [CDMX Eagle](https://github.com/nim442/cdmx-eagle) WebGPU renderer replays it.

**Sponza · Courtyard and arcades · 1:39.52** &nbsp; [1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-sponza-symmetry.mp4) · [Reproduce the walk](WALKING.md#re-run-the-long-sponza-course)

<picture>
  <source type="image/avif" srcset="media/go2-sponza-symmetry.avif">
  <img src="media/go2-sponza-symmetry.webp" width="896" alt="The same Go2 controller guides the robot through both Sponza arcades and back across the courtyard.">
</picture>

Go2 travels **61.64 m** around the courtyard and through both arcades. MuJoCo computes the motion on the recovered floor. Godot renders the original [Sponza scene](https://github.com/Calinou/godot-sponza).

**Go2 · Where do the feet land? · 0:29.06** &nbsp; [1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-stair-contact.mp4)

<picture>
  <source type="image/avif" srcset="media/go2-stair-contact.avif">
  <img src="media/go2-stair-contact.webp" width="896" alt="Go2 climbs the same staircase on a single convex hull at left and separate treads at right. Yellow dots mark the supporting contacts.">
</picture>

All four runs reach the top. **Left**, one convex hull turns the [Godot staircase](https://github.com/snougo/Godot4-FPS-Controller/blob/749dad697406858eb826cdd9961f7a7fcd8b27cd/FPSController_Godot4/scene/map/playground.tscn) into a ramp. **Right**, each tread supports the feet separately. Yellow dots mark supporting contacts in MuJoCo (top) and Isaac Sim (bottom). At **0:16**, the close-up aligns the left front foot on step eight across runs.

**Flowshot · A parked car and two storeys · 0:55.76** &nbsp; [1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-flowshot.mp4)

<picture>
  <source type="image/avif" srcset="media/go2-flowshot.avif">
  <img src="media/go2-flowshot.webp" width="896" alt="Go2 passes through a parked car on the left and stops at the car on the right. The second scene compares two floors of a townhouse.">
</picture>

Watch Go2 cross a [Flowshot](https://github.com/dizmerly/flowshot/tree/24be0c1ef61d5580f7197e0734d69a3d1d4aeccd) street at **0:09**. The left export misses the car’s collision layer. The right keeps it. At **0:24**, a single convex hull fills the townhouse interior on the left. With separate colliders on the right, Go2 walks 6 m on each floor. Godot checks recorded poses at the top right and renders the independent MuJoCo and Isaac Sim runs below.

**Blockout · Keep or ignore an invisible wall · 0:12.22** &nbsp; [1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-invisible-walls.mp4) · [Try the switch](#choose-which-invisible-walls-to-keep)

<picture>
  <source type="image/avif" srcset="media/go2-invisible-walls.avif">
  <img src="media/go2-invisible-walls.webp" width="896" alt="Go2 stops at the yellow line on the left and crosses it on the right. MuJoCo is above, Isaac Sim below.">
</picture>

The yellow line marks an invisible boundary in the [original Godot level](https://github.com/ComfyMitten/godot-3d-level-design-playground/blob/42463a073ae75dfc8f9361eb7d1e6920c1bcf82d/scenes/blockout_examples/example_blockout1.tscn#L695-L712). **Left** keeps the wall. **Right** ignores it. Go2 walks the same 5.76 m route in MuJoCo (top) and Isaac Sim (bottom). Godot replays the measured poses.

All five previews loop. The same [pretrained policy](WALKING.md) controls all 12 joints. A separate controller follows a prescribed route using the simulated body pose. [Playback and sources](media/README.md)

**Ruochen Hou** · [Cite v0.1.0](CITATION.cff) · [中文指南](CONVERTER.zh.md) · [Experiment data](evidence/trials.csv)

## What the converter does

Export **MJCF** and **OpenUSD Physics** from the same Godot scene. The default command reads authored static collisions. A player spawn, a floor estimate and a walking policy are all optional.

This development version adds GridMap cells, a separate Area3D index, layered collision geometry and direct checks against the original Godot physics world. The [tagged v0.1.0 files](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/tree/v0.1.0) remain available.

- [Start with the Go2 preset and an optional trigger task](AREA_TASKS.md) or [check the 10-map results](evidence/route-tasks.md).
- [Convert a Godot scene](#convert-the-included-godot-scene) using the included fixture or a trusted project.
- [Choose a collision method and check the source](STATIC_SCENES.md) when an arch is sealed, a visual covers the ground or a simulation disagrees with Godot.
- [Transfer native collision faces, bake shader colors and replay Go2](SCENE_FIDELITY.md) using a single game level.
- [Inspect the fixed five-project comparison](evidence/static-scenes.md) and the separate open-mesh follow-up.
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
    --out results/level --visuals
python -m grec.audit results/level/model
```

Omit `--visuals` for physics only. The default mode, `layered`, selects enabled static geometry on layer 1. Use `--layer` for a different bitmask, `--frames` to run a trusted procedural scene, or `--roi` to select overlapping geometry. Coordinates use metres and Z up. Godot (x, y, z) maps to (x, −z, y).

Add one of `--route X Y Z YAW_DEG LENGTH_M`, `--suggest-route` or `--spawn-route [CHARACTER_PATH]` to check a straight line. To measure support in Godot and the exported MJCF when foliage obscures the ground, use `--route-source godot` with the original project. The visual measurements remain in the report.

Look for `export_status` and `route_status` in `run.json`. A verified model can have a rejected route or an unavailable proposal. Review skipped shapes and possible convex fill in `model/report.json` even after a successful reload.

| Component | Purpose |
|---|---|
| [Scene extraction](grec/extract.gd) | Collect node transforms, mesh buffers and collision shapes in Godot. |
| [Geometry conversion](grec/convert.py) | Export primitives, heightfields and convex parts to both simulators. |
| [Interaction data](grec/areas.py) | Record trigger geometry, node groups and observable signal connections without generating game logic. |
| [Reload audit](grec/audit.py) | Compare saved shapes, dimensions and transforms with their source records. |
| [Route checks](grec/route.py) | Sample body clearance, visual surfaces and MJCF support along a straight route. |
| [Rectangle merging](grec/merge.py) | Combine compatible coplanar boxes only when they cover a solid rectangle. |

A requested route that passes the geometric checks produces `model/route.json`. Inspect the route before running it. A long open line can lie outside the intended play area. Complex shaders, arbitrary game scripts, automatic joint inference and general multilevel reconstruction remain outside the scope of the static converter.

### Start with a prepared game map

```bash
python -m grec --project "$project" --scene res://level.tscn \
    --preset go2 --suggest-route --static-visuals --out results/robot
```

The preset selects static surface geometry, CSG evaluation, guarded support and USD collision grouping. **Go2 ignores eligible invisible walls by default.** Add `--invisible-walls keep` to respect the original play area. Remove `--suggest-route` for a model without route search. Add `--target-area` and `--avoid-area` with exact paths from `areas.json` to constrain a route. Scoring and pickup visuals are opt-in.

On ten prepared maps, Go2 reached all 200 selected endpoints. **Two of five additional projects** passed the first conversion and route check without follow-up work. Some earlier versions reached the goal while trapping a foot at a seam. [See the first-pass failures, raw distance errors and paired contact study](evidence/route-tasks.md). The [task guide](AREA_TASKS.md) includes an executable fixture and a comparison between base-point and whole-robot sensor events.

### Choose which invisible walls to keep

| Option | Effect on both MJCF and USD |
|---|---|
| `--invisible-walls keep` | Preserve game boundaries on the selected layers. Default for ordinary static exports. |
| `--invisible-walls ignore` | Skip eligible upright world boundaries and explicitly tagged walls. Default with `--preset go2`. |
| `--ignore-wall Limits/East` | Remove just this collision shape. Repeat for more paths. All other walls stay in place. |

Try the [included yard](examples/ledge/yard.tscn) after setup. The route crosses a pickup, a tagged thin wall and a world boundary. The floor, ordinary box and visible fence stay in both exports.

```bash
scripts/godot.sh --path examples/ledge --import
python -m grec --project examples/ledge --scene res://yard.tscn \
    --preset go2 --invisible-walls keep --route 0 0 0 0 6 --out results/yard-keep
python -m grec --project examples/ledge --scene res://yard.tscn \
    --preset go2 --invisible-walls ignore --route 0 0 0 0 6 --out results/yard-ignore
python -m grec.passage --project examples/ledge --scene res://yard.tscn \
    --model results/yard-ignore/model --out results/yard-check --require-selected-open
```

Expect a blocked route with `keep` and an open one with `ignore`. The check reports both the original Godot scene and a temporary copy with the selected walls disabled. Add `--isaac-python /path/to/isaac/bin/python` to check the USD in Isaac Sim too. [Selection rules, passage checks and foot support](STATIC_SCENES.md#invisible-walls-and-passage-checks)

### Convert an outdoor level with a robot route

For an imported, trusted Godot project with an open triangle surface, this example searches for a flat route and saves a separate visual model. Set `project` and the scene path for the local level.

```bash
python -m grec --project "$project" --scene res://main.tscn --out results/outdoor \
    --mode surface --align-front --support-depth-mm 20 --usd-mesh source \
    --static-visuals --bake-materials --suggest-route --route-source godot
```

The 20 mm backing is an experimental Go2 setting. Check clearance below overpasses. Baking requires a working Godot Forward+ renderer. Omit `--bake-materials` for standard visual materials without a graphics device. Use `--bake-csg` for levels built with boolean shapes. Area3D regions remain separate from physical contacts.

Review `run.json`, `model/audit.json`, `model/appearance_audit.json` and `model/route_check.json`. See [the validation study](evidence/scene-fidelity.md) for the tested portions of five maps, including unresolved first-hit differences.

## Walk the doorway with Go2

The motion tests need separately obtained upstream models. Review their terms first. The [acquisition script](scripts/get_deck_inputs.sh) uses Git sparse checkout at fixed revisions. Skip that step if you already have the [required files](#model-sources). The default Go2 policy is [symmetry_v1_77k](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_rl_robotlab). It reads ten frames of joint and inertial observations and commands. This is a third-party locomotion policy.

```bash
source scripts/env.sh
bash scripts/get_deck_inputs.sh --robot-only
python -m research.prepare_policy --download-symmetry
python -m research.walk example/model --out results/door-mujoco
python -m research.gait_check example/model results/door-mujoco --out results/door-mujoco-gait.json
```

For the optional Isaac Sim run, configure a separate Isaac Sim 5.1 Python environment first. Generate link data in the converter environment. Set `ISAAC_PYTHON` to the interpreter in the environment where Isaac Sim is already installed and configured. The launcher uses CPU PhysX and a headless Kit session. The reference machine has an NVIDIA GPU.

```bash
python -m research.robot_spec
export ISAAC_PYTHON=/absolute/path/to/isaac-environment/bin/python
scripts/walk_isaac.sh example/model results/door-isaac
```

The two runs use the same 3.8 m path, symmetry_v1_77k checkpoint, heading correction and ten starting perturbations (seeds 1701–1710). Each output folder contains a summary and per-trial CSV logs. To test another exported level, replace `example/model` with its checked model directory.

| Doorway result | Reached | Median simulated time |
|---|---:|---:|
| MuJoCo 3.9.0 | 10/10 | 6.69 s |
| Isaac Sim 5.1, CPU PhysX | 10/10 | 6.14 s |

[Doorway measurements](evidence/door-symmetry.csv) include elapsed time, forward distance, maximum lateral deviation and minimum base height. Matching arrival counts can coexist with different timing and contacts. The controller uses simulator pose feedback to stay on the line. These runs test one route under specific actuator assumptions.

The [earlier doorway trials](evidence/doorway.csv) used EPPL v5, which produces synchronized hopping. Run with `--policy eppl-v5` after preparing the historical weights to reproduce that specific baseline. The [gait checks](WALKING.md) separate arrival, contact and foot lift.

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

The [archived 96.72 s Sponza tour](media/README.md#archived-sponza-tour) used a separate [HIMLoco checkpoint from rl_sar](https://github.com/fan-ziqi/rl_sar/tree/376d42c9b128f963ab08579762d5a216a976ce39/policy/go2/himloco). The two films above use [wty-yy’s symmetry_v1_77k checkpoint](WALKING.md). All three sources provide third-party controllers for Go2.

The benchmark checks the XML and both ONNX files against their SHA-256 digests and compares each NumPy actor with 128 ONNX Runtime evaluations.

### Reproduce the 80 trials

The historical deck study uses both EPPL actors. Acquire the two pinned sources and prepare their weights separately. The deck rebuilds four surfaces procedurally.

```bash
source scripts/env.sh
bash scripts/get_deck_inputs.sh
python -m research.prepare_policy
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
