# Earlier straight walk in Sponza

[Current films](README.md) · [Archived 96.72 s tour](README.md#archived-sponza-tour) · [Earlier 1080p walk](go2-sponza.mp4) · [Looping preview](go2-sponza.webp) · [1,075 motion samples](../evidence/sponza-go2.csv) · [Run metadata](../evidence/sponza-go2.json) · [All 20 trials](../evidence/sponza-runs.csv)

The quadruped follows a 15.64 m straight line in MuJoCo 3.9.0. Godot 4.7 renders the recorded motion inside Sponza. Physics runs at 200 Hz, and an existing flat-ground reinforcement learning policy updates 12 joint targets at 50 Hz. An outer loop uses simulated heading and cross-track error. The cameras and contact shading are for presentation. The controller does not see these images.

The scene lacked a usable native floor collider for this task. The converter recovered the selected floor and local barriers as 957 static shapes. It checked 8,151 positions in a 0.60 m wide strip around the nominal line. This check only covers that strip. The filmed robot's maximum lateral departure from the line was 0.68 m.

## What happened on the two routes

| Nominal lateral coordinate | v6 runs reaching 15.64 m within 60 s | Notes |
|---|---:|---|
| 0.58 m | 1/10 | Original off-centre line. Nine runs timed out near 13 m. A replay showed contact with a side obstacle. |
| 0.00 m | 10/10 | Parallel centre line chosen after reviewing the first ten runs. The same collision geometry, checkpoint and seeds were reused. |

The film shows centre-line seed 1701. The robot reached the goal at simulation time 21.48 s. The video includes samples at both endpoints, yielding 1,075 frames at 50 fps. The 5.4 s preview uses every second sample from frame 428 through 696 with a different tracking camera. This is a demonstration on a selected route. It does not measure general navigation ability.

## Reproduce the motion

Start with the [converter setup](../README.md#convert-the-included-godot-scene) in the current checkout. The demo was added after the v0.1.0 tag. All commands below run from the repository root. Review the upstream terms and use trusted project copies.

1. Obtain the [Sponza Godot project](https://github.com/Calinou/godot-sponza/tree/96dd6b85ef743d4309804858b1c241bdb4412565) at the linked revision. Set `SPONZA_PROJECT` to its absolute directory and `GODOT_BIN` to your Godot executable.
2. Get the [robot and policies](../README.md#model-sources) and prepare the actor. The demo selects `flat_policy_v6.onnx`. The separate doorway test uses v5.
3. Export the single-floor proxy, simulate the walk and generate transforms. Choose fresh output directories.

```bash
source scripts/env.sh
bash scripts/get_deck_inputs.sh
python -m research.prepare_policy
scripts/godot.sh --path "$SPONZA_PROJECT" --import
python -m grec --project "$SPONZA_PROJECT" --scene res://scenes/sponza.scn \
  --mode single-floor --route -8.22 0 -0.02112101010974024 0 15.64 \
  --out results/sponza
python -m research.sponza_replay --model results/sponza/model --out results/rig
```

The `review` status records that the floor was inferred. The replay script reports the task result and whether the entire CSV matches the recording. Floating-point results can vary by platform. To prepare the exact recorded motion without a new rollout, run `python -m research.sponza_replay --out results/rig` with the pinned robot files available.

## Render the recorded walk

The [Godot renderer](../research/sponza_camera.gd) reconstructs 33 visual part transforms per frame, smooths the camera path and adds soft contact shading. It does not smooth the simulated motion. Use a graphical Godot session with Vulkan support. The following command writes full-resolution frames to a fresh directory. For a new rollout, use the frame count reported by the replay script.

```bash
mkdir -p results/sponza-frames
"$GODOT_BIN" --path "$SPONZA_PROJECT" --rendering-driver vulkan \
  --resolution 1920x1080 --windowed --disable-vsync --audio-driver Dummy --fixed-fps 50 \
  --script "$PWD/research/sponza_camera.gd" -- "$PWD/results/rig" \
  "$PWD/results/sponza-frames" orbit 0 1075 1 png
ffmpeg -framerate 50 -i results/sponza-frames/%05d.png -an \
  -c:v libx264 -crf 19 -pix_fmt yuv420p -movflags +faststart results/sponza-go2.mp4
```

The render parameters after the two directories are the camera mode, first frame, exclusive end frame, stride and image format. For the preview, use `hero 428 698 2 png` and encode at 25 fps. The distributed MP4 and WebP are compressed presentation copies. The input motion log and its hash are provided for comparison.

## Sources

- The arcade uses Crytek Sponza in [Hugo Locurcio and contributors' Godot project](https://github.com/Calinou/godot-sponza/tree/96dd6b85ef743d4309804858b1c241bdb4412565). The original game camera and interface were disabled for the replay.
- The [Go2 model](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2) comes from MuJoCo Menagerie and is based on Unitree Robotics' description. The rendering uses adjusted shell, metal and rubber materials.
- Embry-Riddle Aeronautical University’s Engineering Physics Propulsion Laboratory (EPPL) provides the [flat-ground locomotion checkpoint](https://github.com/eppl-erau-db/go2_rl_ws/tree/146a64d9cec414ead91775fe2d43c722edc7c649/src/unitree_ros2_python/share/models) used here. This repository excludes the upstream scene, mesh files and weights.
