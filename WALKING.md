# Go2 locomotion checks

A robot can reach the end of a route by repeatedly jumping or by dragging a foot. The converter now records arrival, loading and lift separately. The default for new trials is the third-party Go2 **symmetry_v1_77k** policy, distributed in [wty-yy's robot data](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_rl_robotlab). No hardware commands are sent.

## Which policy produced each result?

| Recording or experiment | Policy | Observed behaviour |
|---|---|---|
| Published 21.50 s Sponza straight line | [EPPL flat_policy_v6](media/straight-walk.md) | Quick alternating steps |
| Archived 96.72 s Sponza tour | [HIMLoco from rl_sar](media/README.md#archived-sponza-tour) | Low trunk motion, rear right foot rarely lifted |
| Earlier village and islands trials | [EPPL flat_policy_v5](https://github.com/eppl-erau-db/go2_rl_ws/blob/146a64d9cec414ead91775fe2d43c722edc7c649/src/unitree_ros2_python/unitree_ros2_python/go2_rl_actions_onnx.py#L72-L79) | Repeated synchronous hops |
| Alternative comparison | [FERBIN12 Go2 PPO](https://github.com/FERBIN12/go2-quadruped-locomotion-mujoco/tree/211d5bff1f5ca371b1876a30d2357873fce7a65b) | Alternating gait with high front-foot lift |
| Current CDMX and Sponza films | [symmetry_v1_77k ONNX](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/b9cd72d5046358b4ca6840a3d795d001402e6bfc/go2_rl_robotlab/symmetry_v1_77k_0.7006_bb4a078_20260706/exported) | Diagonal alternation with overlapping support phases |

The [published Sponza records](evidence/sponza-feet.json) clarify why checking trunk motion alone was misleading. The original v6 clip gives 64, 63, 63, 64 lifts in FL, FR, RL, RR order. The longer HIMLoco run gives 169, 169, 162, 21. The [new run on the same course](evidence/sponza-symmetry.csv) gives 163, 162, 162, 163. The two long runs were checked at 200 Hz. The short clip has a 50 Hz trajectory. Compare the four feet within each take. Durations and paths differ.

## Prepare a new run

Follow the [doorway example](README.md#walk-the-doorway-with-go2) to obtain the Menagerie Go2 and generate a checked route. For the default policy choose one of these commands.

```bash
python -m research.prepare_policy --download-symmetry
# Or use the same pinned file from disk
python -m research.prepare_policy --symmetry /absolute/path/to/policy.onnx
```

The source SHA-256 is `a1fef6a745b74a8cf00669d38a6113fe8c74a6b33a611fbfea7ced6607e2b371`. Preparation verifies the digest, extracts numerical arrays and compares the actor with 128 ONNX Runtime evaluations. The simulator processes read the same verified arrays. The Isaac Python environment does not need PyTorch or ONNX Runtime.

```bash
python -m research.walk example/model --out results/new-mj --policy symmetry --speed 0.78
python -m research.gait_check example/model results/new-mj --out results/gait-mj.json
python -m research.robot_spec
scripts/walk_isaac.sh example/model results/new-px --policy symmetry --speed 0.78
python -m research.gait_check example/model results/new-px --out results/gait-px.json
```

Use a fresh destination. The common policy acts at 50 Hz on top of 200 Hz physics. An outer feedback controller uses simulated pose to follow a straight line and ramps up the velocity command. The 450 inputs are ten frames of angular velocity, projected gravity, commands, relative joint positions, joint velocities and previous actions. Samples are oldest to newest within each term. A mixture of eight experts supplies a normalized 32-component embedding for the actor. The 12 outputs adjust the neutral joint targets. See the [observation and action definitions](https://github.com/wertyuilife2/go2_rl_robotlab/blob/28b4516d22617b11aeaf8ead63cc00b0c0bcd1bd/source/robot_lab/robot_lab/tasks/go2/env_cfg.py) and [our implementation](grec/locomotion.py).

The receipt in `input.json` names the source, digest, commanded speed, neutral pose and gains. `summary.json` and the per-seed CSVs retain the actual run. Missing or changed weights stop the trial. For a different comparison, explicitly prepare `--download-ferbin` or `--download-himloco`, then pass `--policy ferbin` or `--policy himloco` to the runner. The historical deck reproduction uses `bash scripts/get_deck_inputs.sh` and `python -m research.prepare_policy` without options. Select `--policy eppl-v5` or `--policy eppl-v6` for the legacy straight-line commands.

## Paired measurements

The following comparisons use the village pickup route and the island route, seeds 1701–1710, with one independent trial in each engine per seed and map. Each row covers 40 trials. The clock starts at the first simulation state. The analysis window starts at 2.00 s and ends strictly before the last 0.35 s.

| Actor | Cruise samples | All four channels at or below 2 N | All four soles above 5 mm |
|---|---:|---:|---:|
| EPPL v5 | 37,471 | 18,735 | 16,078 |
| HIMLoco | 39,854 | 0 | 0 |
| FERBIN12 | 40,661 | 476 | 0 |
| symmetry_v1_77k | 40,585 | 0 | 0 |

[Per-map data](evidence/gait-summary.csv) give a second check. For the 200-run static Godot suite select group `symmetry`, excluding `canal` and `village`. The unmodified village route is named `village-plain`. The separate `village` row uses the optional trigger task. All 200 selected routes finished. Each of 402,849 cruise samples had at least two loaded feet. The maps have different geometry, but the selected paths are flat and pre-screened. This does not establish rough-terrain capability, independent navigation or safe hardware deployment.

- MuJoCo records normal contact force per foot. PhysX records the vertical resultant at each calf. These channels have different meanings. A short unloading interval may occur without a measurable jump.
- The kinematic check reconstructs foot spheres from the logged floating base and 12 joint angles. A new lift requires rising above 10 mm after dipping below 5 mm. Use a flat, known support height. The contact-patch speed is a finite-difference estimate that includes rotation of the spherical foot.
- The gait screen flags frequent synchronous loading and unloading, a nearly stationary or unloaded foot and missing lifts. A flag prompts review. The arrival result stays independent. A disabled contact channel or short window is reported as unmeasured.
- Different gains, observation layouts and feedback laws belong to the deployed configurations. The table compares the complete configurations. The evidence is sampled at 50 Hz and cannot exclude briefer events.

For a short visual comparison, the same island seed (1701) ran with all four historical and current controllers in MuJoCo. In the 500 samples from 2.00 through 11.98 s, v5 had 251 samples with no load above 2 N. The other three had zero. EPPL v6 supported the body on exactly two feet in 424 of those samples, compared with 208 for the current policy. The overlap between successive diagonal pairs is one visible difference.

On the current 99.52 s Sponza replay, a separate 200 Hz contact recording reproduced all 19,905 poses exactly. Of 19,434 cruise samples, 9,051 had two feet above 2 N, 6,678 had three and 3,705 had four. The phase at the initial drop before settling is outside this cruise window.

## Check the camera before rendering

Run [camera_check](research/camera_check.py) with the same camera parameters as the chosen renderer. This example checks the village pickup from the base-centre event. Add `--body-report PATH` to use the whole-body event. Omit `--collect-target` on a route without a pickup.

```bash
python -m research.camera_check "$MODEL" "$RUN/trial_00.csv" --out camera.json \
  --azimuth 123 --elevation -23 --distance 2.60 --end-distance 2.69 \
  --orbit -44 --lead .41 --lift .147 --fovy 47 --collect-target --require-clear
```

For each recorded pose, the check casts rays to the chassis, visual link centres and probes above the feet. It reports blocked time spans, mesh names and segments outside a 16:9 frame. It rebuilds the ray query after the collectible disappears. This preflight uses MJCF display triangles for either trace. Alpha cutouts, robot self-occlusion and USD-specific visual differences still need inspection.

## Re-run the long Sponza course

Use the world from [the original tour](media/README.md). The original recordings and control law remain available for replication. For a new run, the camera follows the original rail by distance. The robot retains its own time and joint states.

```bash
python -m research.sponza_tour --model "$WORLD" --symmetry --trials 10 --out results/new-tour
python -m research.tour_replay --motion results/new-tour/motion.npz --follow-progress --out results/new-rig
python -m research.render_tour --project "$SPONZA_PROJECT" --rig results/new-rig --out results/new-sponza.mp4 --width 1920
```

Use a 1920 × 1080 display or virtual display when the source project forces full screen. The seed 1701 replay contains 4,976 output frames from 19,904 physics intervals. It lasts 99.52 s including the final video frame.
