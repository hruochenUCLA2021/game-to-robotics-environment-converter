# Go2 walks and collision comparisons

The [project page](../README.md) loops all five previews. Download an MP4 for full resolution. To loop at 1080p after cloning the repository, open [walks.html](walks.html) locally and choose a scene. Keep the MP4s beside the player. You can pause, seek, step one frame at a time or watch a footfall in slow motion.

| Scene | Physics | Rendering | Duration | Frames / fps |
|---|---|---|---:|---:|
| [CDMX Eagle · MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-cdmx.mp4) | Isaac Sim 5.1, CPU PhysX | Original WebGPU scene | 79.34 s | 3,967 / 50 |
| [Sponza · MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-sponza-symmetry.mp4) | MuJoCo 3.9 | Godot 4.7 | 99.52 s | 4,976 / 50 |
| [Stair contacts · MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-stair-contact.mp4) | MuJoCo 3.9 and Isaac Sim 5.1, CPU PhysX | Godot 4.7 | 29.06 s | 1,453 / 50 |
| [Flowshot · MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-flowshot.mp4) | MuJoCo 3.9 and Isaac Sim 5.1, CPU PhysX | Godot 4.7 | 55.76 s | 1,394 / 25 |
| [Invisible wall · MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-invisible-walls.mp4) | MuJoCo 3.9 and Isaac Sim 5.1, CPU PhysX | Godot 4.7 | 12.22 s | 611 / 50 |

The two walks and the four panels of the comparison use seed 1701, the [Go2 model from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2) and [wty-yy’s pretrained locomotion policy](../WALKING.md). A steering controller uses the simulated body pose to track the selected route. The legs respond to the robot’s state. The camera and map are outside the policy inputs.

- **CDMX Eagle.** [nim442’s WebGPU scene](https://github.com/nim442/cdmx-eagle/tree/ab1a4e010d7ec23682abaff2cd702c90ef5381af) is an artistic reconstruction of Tenochtitlan. The film replays a 58.8 m run along a canal. The [street model](../CDMX.md) contains 501 static colliders. One support surface was raised 14 mm to align with the visible paving. Boats and people do not participate in the simulation. Pedestrian routes intersecting the trial lane were filtered in the replay. The [city-wide load test](../CDMX.md#whole-city-load-test) covers the same corridor with 111,055 static shapes loaded. Terrain data source: INEGI, Continental relief, 2016. Fuente: INEGI, Relieve continental, 2016. See the [original credits](https://github.com/nim442/cdmx-eagle/blob/ab1a4e010d7ec23682abaff2cd702c90ef5381af/CREDITS.md).
- **Sponza.** The robot travels 61.64 m through [Calinou’s Godot version of Crytek Sponza](https://github.com/Calinou/godot-sponza/tree/96dd6b85ef743d4309804858b1c241bdb4412565). The run uses the same prescribed curve and camera rail as the archived tour below, with a new trajectory and controller. [Ten runs](../evidence/sponza-symmetry.csv) · [Reproduction instructions](../WALKING.md#re-run-the-long-sponza-course).

- **Invisible wall.** The [Blockout level by Cole Szeszulski](https://github.com/ComfyMitten/godot-3d-level-design-playground/blob/42463a073ae75dfc8f9361eb7d1e6920c1bcf82d/scenes/blockout_examples/example_blockout1.tscn#L695-L712) has four world boundaries. The yellow guide marks the one across this route. Each simulator runs Go2 with boundaries kept (left) and ignored (right). Godot replays the recorded poses. The right panels hold at arrival, 9.60 s in MuJoCo and 8.80 s in Isaac Sim. The left panels show the first 9.80 s of runs that timed out at 17.36 s. The closing card summarizes three starts per setting and engine. [Try the options on the included yard](../README.md#choose-which-invisible-walls-to-keep).

**[Stair contacts](https://github.com/snougo/Godot4-FPS-Controller/blob/749dad697406858eb826cdd9961f7a7fcd8b27cd/FPSController_Godot4/scene/map/playground.tscn)** · Go2 climbs ten steps in four independent simulations. The first part uses a common clock. At 0:16 the video switches to one-eighth speed, aligned by the stance of the left front foot. At 0:20 the labels show the distance from each reported contact to the original stair surface. Godot renders all four views. On-screen labels are in Chinese.

**[Flowshot](https://github.com/dizmerly/flowshot/tree/24be0c1ef61d5580f7197e0734d69a3d1d4aeccd)** · The car is translucent during the pass-through so you can follow Go2. The townhouse runs start separately on the second floor (0:24) and third floor (0:40). The first poses play slowly to show the robot being pushed out of the solid hull. Each panel holds its final pose when its run ends. The Godot panel checks the robot’s collision shapes along recorded MuJoCo poses, stopping at the first obstacle. The two rows below replay independent physics runs in a shared cutaway view. On-screen labels are in Chinese.

The animated AVIF previews play at 25 fps with WebP alternatives at 12.5 fps. Their clocks match the MP4s, including the last frame. The raw MP4 files use the playback settings of your video player.

## Archived Sponza tour

The rest of this page documents the earlier 96.72 s HIMLoco recording and its original measurements.

[Download the archived film](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-sponza-tour.mp4) · [Motion and camera data](../evidence/sponza-tour.npz) · [20 trial results](../evidence/sponza-tour-runs.csv) · [Earlier straight walk](straight-walk.md)

A Unitree Go2 crosses the sunlit courtyard, rounds the pillars into the north arcade, walks past both end walls and returns through the central aisle. The film follows one uninterrupted MuJoCo run from rest to a stop. The camera moves around the robot without cuts. The 1080p MP4 contains 4,836 frames at 50 fps.

The archived previews cover the entire **96.72 s** shot. The [AVIF](go2-sponza-full.avif) has 2,418 frames at 25 fps. Other browsers can use the [compact WebP](go2-sponza-compact.webp) with 1,209 frames at 12.5 fps. Both play at the same speed as the MP4 and loop automatically from the final stop back to the starting pose. To pause, seek or watch at 50 fps, use the MP4 or the offline player below.

![The measured Go2 route. The gold outward and dashed coral return paths overlap in the central aisle. Green and blue trace the two galleries.](../evidence/sponza-tour.png)

The map shows the simulated base position every 20 ms over the recovered ground and obstacles. The original scene spans about 23.3 × 14.3 m. The bounding rectangle of the recovered free floor is about 17.0 × 7.9 m, with pillars and walls inside it. Gold and dashed coral share the central aisle in opposite directions. The prescribed curve is 61.66 m long. The filmed base travelled **62.05 m** in the horizontal plane, including small steering corrections. The 96.72 s video includes the initial settling and the final stop.

## Follow the robot on the map

After cloning the repository, open [tour.html](tour.html) locally in a browser with H.264 support. Keep [go2-sponza-tour.mp4](go2-sponza-tour.mp4) in the same directory. The player works offline. Select a chapter to seek to the courtyard, either arcade, or the return leg. The route marker, distance and half-second moving average of ground speed follow the video clock. Telemetry is sampled from the recording at 10 Hz.

## What moves the robot?

- **Scene.** The converter recovered a single ground level and local barriers as 957 static shapes from [Calinou’s Godot version of Crytek Sponza](https://github.com/Calinou/godot-sponza/tree/96dd6b85ef743d4309804858b1c241bdb4412565). The original artwork is visible in the film. The physics model covers the chosen floor. The upper galleries and decorative objects remain outside this evaluation.
- **Route.** A hand-chosen curve runs through the three aisles. An outer steering loop uses the simulator’s base position and heading to correct errors and slow down for turns. It commands up to 0.78 m/s forward on the straights. The robot has no visual navigation input.
- **Walking.** A pretrained reinforcement learning controller supplies joint targets at 50 Hz. The tour uses the [Go2 HIMLoco checkpoint distributed by rl_sar](https://github.com/fan-ziqi/rl_sar/tree/376d42c9b128f963ab08579762d5a216a976ce39/policy/go2/himloco). See the [HIMLoco project](https://junfenglong.com/HIMLoco/) for the underlying method. This community checkpoint uses six recent observations to estimate motion and a latent state. No policy was trained here.
- **Dynamics.** MuJoCo 3.9.0 simulates the [Go2 model from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2) at 200 Hz. The base and joints follow the simulated forces continuously. The controller receives no prerecorded joint sequence.
- **Rendering.** Godot 4.7 reconstructs the 33 visual parts using recorded physics poses, a smooth camera rail, local fill lights and contact shading. Each 20 ms video frame uses equal exposures at the start of the interval and 5 ms later to soften fast leg motion. The camera is interpolated between samples. Robot poses come directly from the simulator.

### How well do the two floors line up?

We [checked the actual path](../evidence/sponza-tour-check.json) at all four foot centres for each of 19,344 physics intervals, including the swing phase. All **77,376** vertical probes hit both the visual mesh and the MJCF. The visible stone surface sits about **5.46 mm above** its physics proxy. This measures a surface offset, independent of solver penetration. No height correction was applied to the rendered robot.

A separate check cast 183,768 rays from the camera to the body origin, 33 part centres and four points around the torso. No ray hit the Sponza mesh more than 4.7 cm short of its target. This checks the sampled sight lines along the filmed route.

## Why this controller?

The [earlier 21.5 s film](straight-walk.md) used `flat_policy_v6.onnx` from [Embry-Riddle Aeronautical University’s Engineering Physics Propulsion Laboratory (EPPL)](https://github.com/eppl-erau-db/go2_rl_ws#policy-information). Its authors describe training in Isaac Lab. Both EPPL and rl_sar supply third-party policies for the Unitree robot. Neither film uses a factory walking controller.

We reran **both controllers on the new curved route**, pairing ten initial position and heading offsets. The table shows medians across the same ten seeds, 1701–1710. The video uses HIMLoco seed 1701. The [per-run CSV](../evidence/sponza-tour-runs.csv) also records contacts outside the foot–floor pairs and the opposing-contact diagnostic. Both counts were zero across these runs.

| Measure | EPPL v6 | HIMLoco |
|---|---:|---:|
| Completed the tour | 10/10 | 10/10 |
| Peak lateral error | 18.55 cm | 5.84 cm |
| Base height standard deviation | 4.53 mm | 2.85 mm |
| Vertical speed RMS in world coordinates | 0.1123 m/s | 0.0376 m/s |
| Joint acceleration RMS | 125.21 rad/s² | 54.98 rad/s² |
| Roll standard deviation | 0.81° | 0.86° |
| Pitch standard deviation | 0.95° | 1.06° |

The filmed controller reduced vertical motion and tracked the turns more closely. Roll and pitch varied slightly more. These are results from one selected route and two controller configurations. The route, speed and contact parameters were chosen during development. The starts are perturbations of one scene.

**Measurement details.** Peak error and path length include the entire 50 Hz record. Other motion statistics omit the first three seconds and the final 0.7 m of route progress. Joint acceleration uses first differences of the 12 recorded velocities at 20 ms intervals. A run must enter the last 8 cm of the curve and stay upright through a 1.4 s settling interval. Fall, heading and cross-track limits are in the [runner](../research/sponza_tour.py).

Both configurations use the same model, steering law, 5 ms physics step and velocity-dependent torque cap of 23.5 N·m. Self-collision is disabled. The comparison uses a common 10 ms foot contact time constant and the first three foot impedance parameters `[0.1, 0.99, 0.011]`. These contact settings differ from the earlier straight walk. Neutral angles, observation scaling, initial height and PD gains follow the selected controller setup. HIMLoco uses gains 40 and 1 with 0.320 m initial base height. EPPL uses 25 and 0.5 with 0.348 m. The comparison therefore includes the controller adapters and their settings. All results are for simulation.

## Replay the film

Start in the current repository root with the [Python environment and Godot executable](../README.md#convert-the-included-godot-scene) configured. Use a trusted copy of the [pinned Godot project](https://github.com/Calinou/godot-sponza/tree/96dd6b85ef743d4309804858b1c241bdb4412565) and set `SPONZA_PROJECT` to its absolute path. Use Linux with a Vulkan display and install FFmpeg with libx264 and ffprobe. The project excludes the original scene, meshes and policy weights.

To render the recorded motion, only the [robot model files](../README.md#model-sources) are needed alongside the map. The existing input script obtains the model and the two EPPL policies. Playback does not evaluate any weights.

```bash
source scripts/env.sh
bash scripts/get_deck_inputs.sh
scripts/godot.sh --path "$SPONZA_PROJECT" --import
python -m research.tour_replay --out results/tour-rig
python -m research.render_tour --project "$SPONZA_PROJECT" \
  --rig results/tour-rig --out results/sponza-tour.mp4
```

For a short test, append `--width 640 --first 1700 --end 1720` and choose another output name. The [renderer](../research/render_tour.py) starts a Godot window and passes a bounded queue of raw frames to FFmpeg. The full render writes a high-quality master. The distribution copy uses additional H.264 compression. The inline AVIF takes every second master frame and holds it for 40 ms. The WebP takes every fourth frame and holds it for 80 ms. Both start at frame 0 and run through 96.72 s. The shot has no cuts, resets or speed changes. The [earlier 9.8 s excerpt](go2-sponza-tour.webp) remains available separately.

## Run the physics again

Keep the setup above. Obtain [himloco.pt at revision 376d42c](https://github.com/fan-ziqi/rl_sar/blob/376d42c9b128f963ab08579762d5a216a976ce39/policy/go2/himloco/himloco.pt) and set `HIM_CHECKPOINT` to the file path. The runner checks SHA-256 `d9945f85a39944aaf241a67f7d2b25a15326a0222d0e503aeb05a7f188430509` before reading only its numeric tensors.

```bash
source scripts/env.sh
python -m grec --project "$SPONZA_PROJECT" --scene res://scenes/sponza.scn \
  --mode single-floor --route -8.22 0 -0.02112101010974024 0 15.64 \
  --out results/sponza
python -m research.sponza_tour --model results/sponza/model \
  --him "$HIM_CHECKPOINT" --out results/tour-run
python -m research.tour_replay --motion results/tour-run/motion.npz \
  --out results/tour-rerun-rig
python -m research.plot_tour --model results/sponza/model --out results/tour-route.png
python -m research.check_tour --source results/sponza/source \
  --model results/sponza/model --out results/tour-check.json
```

The plot and geometry check above use the published motion record. The export command preserves the original floor selection and the reference 15.64 m strip check. The [tour script](../research/sponza_tour.py) drives the longer curve on that same MJCF. The original strip check only covers the straight route. The converter flags the inferred floor for review. The runner compares the new log with the film after the rollout. It reports differences for the state and command trace and for every physics pose. Floating-point results can vary across machines. A rerun needs the same frame count to use the recorded camera.

To repeat the full controller comparison, run `python -m research.prepare_policy` for the EPPL setup, then add `--paired` to the `research.sponza_tour` command with a fresh output directory. Compare its `runs.csv` with [the reference table](../evidence/sponza-tour-runs.csv). This experiment is separate from the [doorway and deck benchmarks](../README.md#walk-the-doorway-with-go2).

### Recording format

Open [sponza-tour.npz](../evidence/sponza-tour.npz) with `numpy.load(path, allow_pickle=False)`. The world is right-handed with Z up. Joint order follows [grec.go2.NAMES](../grec/go2.py). All lengths use metres and angles use radians except the camera field of view.

| Array | Shape | Columns in order |
|---|---:|---|
| `trace` | 4,836 × 44 | Time, base XYZ, quaternion WXYZ, progress, lateral error, heading error, three command values, 12 joint positions, three local linear velocities, three body angular velocities, 12 joint velocities |
| `qpos` | 19,345 × 19 | Base XYZ, quaternion WXYZ and 12 joint angles at 200 Hz, including the last physics step |
| `camera` | 4,836 × 7 | Eye XYZ, target XYZ and vertical field of view in degrees at 50 Hz |
