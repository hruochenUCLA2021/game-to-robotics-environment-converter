# What a successful walk can miss

We tested one automatically selected straight, level route per static scene. Go2 reached the endpoint in all 100 MuJoCo and 100 Isaac Sim trials on the final ten inputs. These are **development results on prepared maps**. In the first pass on five additional projects, two met the requirements without further work. The most informative failures concerned support seams and the difference between a base point and a robot body.

[Inputs and revisions](automatic-inputs.csv) · [Routes](automatic-routes.csv) · [Trial records](automatic-trials.csv) · [Segment results](automatic-rays.csv) · [How to reproduce](../AREA_TASKS.md)

## What was held constant

- The trusted static copies omitted scripts, plug-ins and sound where appropriate. The source projects remain separate. The inputs include reused assets and are a convenience sample. The five previously studied maps use the same prepared projects as the [earlier comparison](scene-fidelity.md).
- Godot 4.7, MuJoCo 3.9.0 and Isaac Sim 5.1 CPU PhysX. Same pinned Menagerie Go2, EPPL `flat_policy_v5`, feedback controller and initial seeds 1701–1710 in each simulator. Physics advances by 5 ms. The controller runs at 50 Hz. Initial lateral offset is uniform within ±0.12 m and yaw within ±0.045 rad. Both engines use their default trial contact settings. Policy and input links are in [model sources](../README.md#model-sources).
- The controller tracks a line using simulation state. Route selection is offline. These trials measure neither visual navigation nor stair climbing. They cover one corridor per scene, even in a much larger level. Inspect `route_source` and the source-specific preparations before comparing.
- Final command after import is `python -m grec --project "$project" --scene "$scene" --preset go2 --suggest-route --out "$out"` with the two extra options listed below for navigation and dungeon. No hand-entered route coordinates. See the [preset](../AREA_TASKS.md) for geometry details. The extra options and input repairs are post-hoc work.
- The route table contains **34 rows**. The two groups `known` and `additional` make up the 20 final map/backend pairs. `first`, `task` and `range` are separate comparisons. The 340 trial rows, the contact study and the sensor results reuse runs or initial conditions. Never add the three tables as independent samples.

| Scene | Metres | Source and intervention |
|---|---:|---|
| stairs | 38.80 | Previously studied. Traverses the flat part of the scene. |
| rooms | 58.80 | Static compatibility copy. Moving platforms omitted. Four internal floor seams treated. |
| islands | 15.96 | Bounded search windows. Local support beneath an open terrain panel. |
| world | 23.84 | Static level, no route coordinates supplied. |
| ramps | 38.80 | Automatically selected flat line. Earlier manually constrained study used 28.84 m. |
| navigation | 8.84 | No authored solids. First pass refused. Explicit `--collision-mesh NavigationRegion3D/LevelMesh` on the visible level. Visual reference only. |
| platformer | 3.76 | First pass passed. This line tests only a small part of the map. |
| dungeon | 46.48 | First pass reported 27 conversion issues. A verified CSG cover and `--match-jolt-scales` handle the room and 26 scaled primitives. |
| blocks | 46.84 | First pass failed the clean-input criterion. A disposable copy points two serialized eye-texture cache paths at the included images. Imported and read with software OpenGL through a virtual display. |
| village | 14.84 | First pass passed. The unconstrained route intersects a static hazard sensor. |

The first pass on the additional inputs used a prior implementation of the same preset, with whole-panel backing and source USD mesh grouping. Only platformer and village had usable, clean routes. Their 40 trials reached the endpoint. Navigation lacked a collision source, dungeon had omitted shapes, and blocks needed import repairs. The current automatic pass on the prepared versions should not be quoted as first-pass coverage. Each model was re-exported and checked against the files used in the measured runs. The numbers include all trial outcomes for each designated version.

## Collision seams

[All 880 records](seam-trials.csv) · [Per-condition counts](seam-groups.csv) · [PhysX box probes](box-contact.csv)

The MuJoCo contact monitor samples every 5 ms. It flags a foot with a downward normal (vertical component ≤ −0.95 and normal force > 2 N), a single contact exceeding ten robot weights, or two such contacts on the same foot with a normal dot product ≤ −0.95. A legitimate obstacle can also trigger a check. These are simulation diagnostics. The forces below do not describe hardware loads. Isaac Sim logs calf contact forces with different semantics and has no corresponding per-step direction check.

| Island deck, seeds 1701–1900 | Arrivals | Trials with downward normals | Trials with opposing contacts | Largest single normal force |
|---|---:|---:|---:|---:|
| Whole-panel guard, original 4 mm sheet | 175/200 | 200 | 0 | 185 N |
| First partition with vertical edges | 200/200 | 0 | 5 | 285,695 N |
| Vertical edges, final top layout held fixed | 200/200 | 0 | 4 | 285,799 N |
| Sloped internal sides, same layout | 200/200 | 0 | 0 | 206 N |

The first ten runs informed development. Seeds 1711–1800 initially extended the thin and vertical comparison. A separate 1801–1900 range was set aside for the revised design. The matched-layout vertical control was added after seeing the earlier defect. All runs share one 15.96 m corridor and the default foot parameters. Each comparison reuses the initial state for the same seed. The first 100 trials in each condition are grouped as development in the CSV.

The original island panel had 47 possible overlaps with lower surfaces. Treating it as one sheet left all 8,320 support samples over a 4 mm proxy. The final conversion backs 383.63 of its 447.77 projected square metres. Two backed pieces support the route. In the matched comparison, 20 split panels produced 188 pieces. The maximum top-outline Hausdorff distance was below 1e-7 m across the two versions. The USD scene, route, source-mesh mapping and support IDs were identical. Only the interior lower edges changed. At seed 1742 the **first** vertical partition trapped the left front foot at 13.58 s for 1,331 opposing-contact steps in total. Its peak was 285,612 N and it reached the goal in 30.96 s. The revised run peaked at 180 N and took 23.92 s.

In rooms, the original five box proxies form a cross. Of 40 starts, **6** produced opposing contacts despite 40 arrivals. Keeping overlaps inside adjacent compatible boxes reduced this to **0** with 40 arrivals, including the additional 30 starts. Peak single-contact force fell from 285,601 to 201 N. A preliminary mesh treatment increased the raw segment disagreements from 199 to 233. Outward rounding by one float32 spacing per horizontal half-extent (0.954 μm here) restored the boundary hits. On five changed border samples there were four fixes and one new disagreement. The final count is 196. The four missing corners of the cross remain open. Interrupted files from the first additional run were validated against the complete retries and counted only once.

The separate 63-case box probe varied footprint, depth, placement and representation. All walks reached their goals. Under Isaac Sim 5.1 CPU, the full meshes at depths through 2 m had no material-face-index warnings in this probe, while the tested full meshes from 4 m up produced them. Splitting the caps from the rest for the tested deep meshes removed the warnings. Positions varied across the grid. The 2 m grouping threshold is an empirical heuristic. The logs for the final ten maps contained no `InternalFaceIndex` messages.

## Source agreement

Use the first native hit on each finite segment. A hit/miss change or distance difference over 10 mm counts as a disagreement. The five fixed input sets contain 4,096 segments each. Godot reference distances reproduced on the same ordered segments.

| Final automatic settings | MuJoCo | Isaac Sim |
|---|---:|---:|
| stairs | 75 | 0 |
| rooms | 196 | 122 |
| islands | 102 | 69 |
| world | 48 | 0 |
| ramps | 124 | 0 |
| **Total out of 20,480** | **545** | **191** |

The [earlier per-scene study](scene-fidelity.md) used different settings, including explicitly frozen platforms. Its 543 and 176 counts are a separate experiment. The additional dungeon diagnostic comprises 8,170 different targeted segments. It recorded 629 and 1,114 disagreements, respectively. All occurred among the 1,144 starts flagged by a conservative overlap test. The other 7,026 had zero disagreements at this tolerance. The totals retain both sets, including the 26 matched Jolt scale messages in the native query report. An origin flag alone does not establish the cause.

## Static sensors

[Measured task outcomes](task-trials.csv) · [Independent Godot overlap queries](native-areas.csv)

In Village Dawn all 20 original runs crossed `MovingSpikes`. With `--avoid-area MovingSpikes`, none did. Adding `--target-area Coin00` yielded a third line. All 20 entered the target once, avoided the hazard and reached the endpoint. The route lines run in +Y at X = 0.86, 1.50 and −2.94 m for 14.84 m. All three share byte-identical physical files and area definitions. The optional first-entry reward gave one per run, with zero by default. At seed 1701 the full Go2 shape reached the trigger at 5.62 s in MuJoCo and 5.00 s in Isaac. The respective base-point times were 6.12 s and 5.42 s. Hiding a visual at either event leaves physics and controls unchanged.

The [Silver Demon Studios starter kit](https://github.com/SilverDemons-PK/3D-Platformer-Kit/tree/a3f2215367b0662194fdc4a2371a96a3b0240e50) has two different sensors. A nominal-start check let ten of twenty base points spawn inside `Coins/Coin/Range`. Guarding the lateral interval eliminated these point starts but all twenty whole bodies already intersected it. Including the Go2 reset envelope and trying diagonal candidates found a 7.778 m line. All twenty full bodies now start outside and enter after 0.56–0.64 s. None contacts the stationary inner triangle sensor. The original script moves the coin. An outer range event is insufficient to infer a pickup.

The native comparison covers 100 trajectories, 80,348 poses and 23 Go2 solids per pose. All 141,862 comparable analytic point/area pairs agreed. The inner concave surface is excluded from point equivalence. As a positive control, a 22 mm sphere detected a face of that mesh where the point query did not. The native check uses trusted detached scene shapes, authored mask filtering, and isolated Godot queries. It samples static geometry at 50 Hz. Between-sample crossings, signal ordering, moving scripts and reward learning are outside this test.

### Standalone comparison

The [portable comparison](portable-areas.csv) repeats the same 100 trajectories without a Godot process. It uses the exported Coin00 and MovingSpikes boxes and the outer attraction sphere. The inner concave sensor has no analytic interior and is excluded. On 141,862 sampled area/pose pairs, both the base membership and whole-robot occupancy matched the native queries. The last check compares each of the 23 primitives, or 3,262,826 binary intersections.

An initial distance-only implementation differed for one right front thigh at 5.86 s in village MuJoCo seed 1705. The boxes were separated by about 0.746 mm along a face normal while the distance query returned zero. This did not change the first robot entry. Using explicit separating axes for box pairs removed that disagreement on replay. These are regression measurements on the same data used to diagnose the discrepancy. No equivalence is claimed for arbitrary shapes, transforms or new scenes.

We also isolated the affected groups in the compiled MJCF and probed the top of each of 20 split island panels at 1,024 positions, plus 512 upward probes under its protected overlaps. There were no changed hits or discrepancies above 0.5 mm against the whole-panel baseline. The test sampled triangle areas away from exact borders. In rooms, 40,804 probes in the four open corners of the floor cross still missed. All 40,602 interior floor probes still hit. This comparison tests the exported groups in isolation and is separate from the raw Godot segment counts.
