# Testing static game levels

**One physical file can reload successfully and still block a valid path.** We checked serialized models, measured first contacts against the original Godot physics world, and then sent a Go2 through selected paths. These tests cover particular levels, robot settings and positions.

[Input revisions and route coordinates](static-inputs.csv) · [Ray comparisons](static-rays.csv) · [Go2 trials](static-trials.csv) · [Converter guide](../STATIC_SCENES.md)

## Five projects selected before conversion

The comparison used a clean copy of [the earlier implementation](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/tree/0a47f70ebce98b7d049ccba2b6df3a843e427b82) and a local snapshot of the layered converter. We fixed the code and comparison rules before selecting the new projects. We fixed the source queries and route labels before running either converter. The later surface experiments below are exploratory.

The sample was chosen for accessible static Godot 4 scenes from different authors. It is small and nonrandom. The reference projects were stripped of gameplay scripts, audio and editor extensions. Authored transforms, collision geometry, layers and model import settings were retained. Godot 4.7 ran the queries, including built-in Jolt for the two Jolt projects. The early rooms demo reported legacy shader and animation-track errors. Some scenes contain unsupported static CSG or objects intended to move. The counts below cover extracted geometry.

| Project and pinned scene | Exported shapes in both versions | Labelled 6 m route | Blocked example | Unbounded suggestion, candidate | Through spawn, candidate |
|---|---:|---|---|---|---|
| [stairs](https://github.com/Visssarion/Godot-Stair-Step-Controller-Demo/blob/e9ed3b29e7baa3d0685ce70cfba7ec19a76a7d78/Scenes/test_map.tscn) | 487 | Passed both | Rejected by both | Unavailable | Passed |
| [rooms](https://github.com/TokageItLab/3d-platform-test-for-godot4/blob/2bfdb73539f7e26827a2fe76b1485d90f8e6b119/Scenes/PlayScene.tscn) | 54 | Passed both | Rejected by both | Passed | Passed |
| [islands](https://github.com/gdquest-demos/godot-4-3d-third-person-controller/blob/b3bd6e81084f568be8aa44a69a0c2b1e52e806b3/main.tscn) | 59 | Rejected by both | Rejected by both | Unavailable | Unavailable |
| [world](https://github.com/alvarognnzz/Godot-Prototyping-FPS-Controller/blob/e2f7dd2ff0efe3ec23bc5641e7b528c743103235/scenes/world.tscn) | 5 | Passed both | Rejected by both | Passed | Passed |
| [ramps](https://github.com/luciusponto/godot_first_person_controller/blob/bd723762963529c52e1085529e3e8396e4e7df58/addons/first_person_controller/examples/scenes/sprint_example.tscn) | 165 | No label | No label | Unavailable | Unavailable |

Both versions reloaded both formats on all five levels. On the unbounded search the earlier command exited unsuccessfully in three cases after exporting geometry. The new command retained the verified result and reported the search limit separately. Both produced eligible global lines on two of five maps. The spawn procedure used an explicit player path, including `Player` on the islands level where a grenade was also a CharacterBody3D.

The reference area extended 15 m in each horizontal direction from the player. We looked for flat, straight lines near the spawn height. Each reference line used 13 tracks across 0.60 m and longitudinal samples every 25 mm. Downward support, upward clearance and five horizontal probe heights were checked in Godot. The ramps actor started on a steep slope and the flat protocol found no eligible labelled pair. Its later flat-area test has a different location.

### First contacts

Each scene contributed 2,048 vertical and 2,048 oblique segments. The same 20,480 first-hit queries were evaluated for each version. A disagreement is an extra hit, a missing hit or a hit distance differing by more than 10 mm.

| Pair | Earlier | Layered |
|---|---:|---:|
| Godot and MuJoCo | 1,944 | 1,944 |
| Godot and Isaac Sim | 6,426 | 2,174 |
| MuJoCo and Isaac Sim | 6,328 | 992 |

The primary count includes rays that begin inside proxies. First-hit conventions can differ there. The CSV reports possible starting overlaps and a separate diagnostic for the remaining origins. The mask is model-dependent, so use the full denominator for the comparison. The Isaac Sim improvement was concentrated in the stairs and islands levels. Matching results between the two target engines can still disagree with Godot.

### Robot results

On the three accepted labelled lines, each version ran ten trials in each engine with the same [third-party EPPL v5 flat-ground policy and robot inputs](../README.md#model-sources), seeds 1701–1710, 50 Hz decisions and 5 ms physics. The command uses simulated pose feedback. These trials evaluate locomotion on a known line without visual navigation or policy training.

| Engine | Earlier | Layered |
|---|---:|---:|
| MuJoCo 3.9.0 | 29 / 30 | 29 / 30 |
| Isaac Sim 5.1, CPU PhysX | 20 / 30 | 30 / 30 |

All misses were timeouts on the stairs test level's **flat floor**. With `--mode components --usd-mesh convex-hull` the candidate reproduced the earlier shape records, MJCF and USD there byte for byte. With triangle mode the MJCF and shape records stayed the same. The Isaac Sim result changed from 0/10 to 10/10 on that one line. No trial was substituted for the rejected island line.

## Development and follow-up cases

### Blue platform

The [3D Platformer Kit](https://github.com/SilverDemons-PK/3D-Platformer-Kit/blob/a3f2215367b0662194fdc4a2371a96a3b0240e50/Scenes/demo_scene.tscn) was used during development. On the original 5.96 m line the complete scene's visible coin intercepted 182 of 3,120 samples. The trigger-only branch was preserved, then the affected support rays were recast. No solid obstacle was removed. The raw detections and corrected measurements are both available in a fresh run.

For the blue platform only, we compared three representations inside the same region. The table uses 4,096 axis-aligned segments and 16,384 fresh oblique segments. Each column gives the number of disagreements relative to Godot. The two target engines had the same disagreement counts.

| Representation | Shapes | Axis-aligned | Oblique | Sphere drift, MuJoCo / Isaac Sim |
|---|---:|---:|---:|---:|
| One hull | 1 | 763 | 4,738 | <0.01 / <0.01 mm |
| CoACD | 24 | 5 | 59 | 73.41 / 71.89 mm |
| Layered | 11 | 0 | 0 | <0.01 / <0.01 mm |

All three passed the 3,120 vertical probes on the central corridor. All three also achieved 10/10 arrivals in each simulator on that corridor. A separate earlier USD hull-refitting test placed the settled sphere's bottom 29.66 mm below the reference. The static triangle setting reduced that local error to less than 0.01 mm. The sphere started at (0, 11, 6) with radius 0.1 m and mass 1 kg. These checks distinguish performance along a selected track from fidelity elsewhere on the same platform.

### Open terrain and a second source of evidence

The original islands component hull enclosed free space above the playable surface. After observing that failure we added `--mode surface`. The route still crossed foliage, so the conservative visual check continued to reject it. Native source queries verified the ground without using those leaves as support. All 1,105 off-height visual samples remain in the report. In the negative example all 65 horizontal rays hit a tree. It remained rejected.

Using `--mode surface --support-depth-mm 20 --route-source godot` on this prepared level yielded 2,173 colliders. Compared with the original 4,096 Godot probes, disagreements fell from 1,431 to 105 for MuJoCo and from 1,330 to 145 for Isaac Sim. This comparison uses the same map that motivated the repair. The model retains approximations.

Both engines reached the end on all ten trials for each of the original 6 m line and a 16 m line through the player's spawn. The longer line spans the spawn, so the initial robot position differs from the player's exact location. One Isaac Sim job failed during teardown after writing all traces. A clean rerun reproduced all ten CSV files exactly. One earlier Isaac Sim query batch also required a clean shutdown rerun with identical hits. The experiments used CPU physics in headless mode.

### Backing thickness and clearance

We isolated the 1,000 m square floor from the stairs test level. Its upper face stayed at +2 mm. Both one mesh and two triangular meshes were tested at 4, 10, 20, 40, 80 and 500 mm thickness, with ten MuJoCo starts per condition. Only seed 1702 at 4 mm timed out, once per partition. The remaining 100 trials above 4 mm reached the end. An independent low-clearance fixture showed that extending a surface down can block a lower passage. Keep backing opt-in and inspect both sides.

## Reading the files

- `round4-published` and `round4-candidate` in the trial table are the fixed comparisons. `static-inputs.csv` contains the source references and exact labelled coordinates. The two game gravities above Earth gravity were recorded. The robot simulations use 9.81 m/s² throughout.
- `fidelity` is the blue-platform experiment. `final` is the regression set using the original and suggested platform routes, the metric doorway and the TPS hall. `events-v1` covers the original test marker.
- `single-contact`, `thickness`, `island-development` and `region-checks` are exploratory. For the islands group, `world-positive` and `spawn` use 4 mm shells. `backed` and `depth20` use 10 and 20 mm of downward backing respectively. The `-stairs` variants refer to the separate stairs test map. `region-checks` used bounded searches and selected two 28.84 m flat lines. Neither establishes that a robot can negotiate stairs or a steep ramp.
- The trial CSV includes simulation time, forward distance, minimum base height, maximum lateral deviation, sample count and the SHA-256 of the underlying trajectory CSV. Repeated baselines and post-hoc controls are separate groups. Do not pool these rows as independent maps. The static comparison files contain numerical observations only. Upstream content and full per-step logs are excluded.
