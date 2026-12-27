# Static scenes, original collision faces and material transfer

We revisited [five previously tested levels](static-scenes.md) after seeing their failures. Each simulator was evaluated against the same **20,480 finite segments** as in the earlier test. The table compares the earlier layered conversion with **selected settings for known scenes**. These numbers measure progress on development data. A new project can require other choices.

[Scene revisions and labelled lines](static-inputs.csv) · [First-hit counts](fidelity-rays.csv) · [Route summaries](fidelity-walks.csv) · [Per-trial records](fidelity-trials.csv) · [Materials](fidelity-materials.csv) · [Usage](../SCENE_FIDELITY.md)

## First hits against Godot

A disagreement means one side missed or the closest hit locations along the segment differed by more than 10 mm. Each cell reports disagreements on 4,096 queries. A matching ray says little about the resulting contact impulse. The data include every start position.

| Map | Earlier MuJoCo | Revised MuJoCo | Earlier PhysX | Revised PhysX | Additional choices |
|---|---:|---:|---:|---:|---|
| stairs | 115 | 75 | 43 | 0 | Front-aligned sheets |
| rooms | 199 | 194 | 427 | 107 | Native CSG and frozen platforms |
| islands | 1,431 | 102 | 1,330 | 69 | Front-aligned sheets |
| world | 62 | 48 | 134 | 0 | Native CSG |
| ramps | 137 | 124 | 240 | 0 | Native CSG |
| **All** | **1,944** | **543** | **2,174** | **176** | 20,480 per target |

Each revised export used `--usd-mesh source`. Front-aligned cases used `--mode surface --align-front --support-depth-mm 20`. The other three used layered geometry and `--bake-csg`. Only rooms used `--freeze-bodies animatable`, fixing 15 colliders at their initial poses. All cases retained the original layer-1 selection. Floor sampling belongs to route tests. It leaves the collision geometry alone.

- The earlier reference used Godot 4.7 with each project's configured physics engine. We reproduced the ordered segments and all saved first-hit distances exactly. In rooms and world, 26 and 97 same-distance hits returned different node names on overlapping surfaces. The table still scores against the earlier distances.
- In a separate paired run, changing only the USD mesh representation left all five MJCF files byte-identical. The PhysX counts became 0, 427, 69, 134 and 240 in table order. Independently enabling native CSG reduced rooms to 122, world to 0 and ramps to 0. Freezing moving platform geometry then reduced rooms to 107.
- The static projects omit gameplay scripts, audio and editor extensions. A separate rooms copy updated obsolete shader identifiers and removed legacy skeletal animation tracks from five inactive player animation resources. Four collision files and all four hit arrays matched the same configuration before this cleanup. The original repository stayed intact.
- A conservative start-overlap diagnostic flagged 463 of the 543 remaining MuJoCo discrepancies and 171 of 176 in PhysX. It can overcount and does not establish a cause. Changing the Godot reference to report inside starts moved the island counts to 143 and 0 and the rooms counts to 325 and 120. The primary table keeps the original rule. The CSV includes both calculations.
- Closed convex meshes with one proxy and at most 128 original triangles now stay together. This reduced the number of USD mesh prims on stairs from 1,442 to 486, rooms from 92 to 34, world from 17 to 6 and ramps from 486 to 174. All first-hit totals were unchanged. The rooms PhysX median arrival time moved from 7.81 to 8.05 s. Shape grouping can affect contact dynamics.

## Go2 trials

Each entry uses the same [EPPL flat-ground feedback policy](../README.md#model-sources), 50 Hz commands, a 5 ms physics step, Earth gravity and seeds 1701–1710. The policy outputs joint targets. A heading and lateral error controller requests forward travel on a selected line. The tests use MuJoCo 3.9.0 and Isaac Sim 5.1 with CPU PhysX. The map name does not indicate the terrain crossed.

| Case | Length | MuJoCo arrivals | PhysX arrivals | Median duration in seconds, MuJoCo / PhysX |
|---|---:|---:|---:|---:|
| stairs | 6 m | 10/10 | 10/10 | 9.36 / 7.81 |
| rooms | 6 m | 10/10 | 10/10 | 9.36 / 8.05 |
| islands | 6 m | 10/10 | 10/10 | 9.36 / 7.81 |
| world | 6 m | 10/10 | 10/10 | 9.36 / 7.82 |
| ramps, later suggestion | 28.84 m | 10/10 | 10/10 | 42.63 / 35.76 |

Four previously labelled positive lines passed and the four labelled blocked lines were rejected. The fifth line was suggested later on a **level** section within the original 30 m search square around the player. The robot did not climb stairs or ramps. We checked trajectory timestamps, endpoints, per-foot contact samples, hashes and exit statuses. The aggregate contains 80 labelled trials and 20 exploratory trials. These are repeated starts on five lines. They cannot estimate navigation success on unseen maps.

The route checks used `--route-source godot`. The original island line crosses decorative foliage, so its visual-height check still fails. The Godot collision support check passes there. A separate 15.96 m island line found without manual XY bounds passes both checks at all 8,320 sampled positions. This line is the one used for the automatic-route replay. The separate 16 m line goes through the player spawn.

## Did adding art change any measured motion?

We compared `scene.xml` with `with_visuals.xml` and `scene.usdc` with `with_visuals.usda` on three scene variants. The six sets of ten same-backend pairs produced **60 byte-identical pairs of trajectory CSVs**. These 120 runs are controls, separate from the 100 arrivals above. They compare loaded scenes with and without visual assets. Rendering followed the physics trials. The two simulators produce different trajectories.

| Variant | Baked surface instances | Atlases | Visual triangles, USD / MJCF | Collision shapes, USD / MJCF |
|---|---:|---:|---:|---:|
| Static islands, 15.96 m | 339/340 | 14 | 170,884 / 346,230 | 98 / 2,173 |
| Islands with captured actors, 16 m | 347/353 | 19 | 223,364 / 398,710 | 98 / 2,173 |
| World, 6 m | 6/6 | 6 | 68 / 68 | 6 / 6 |

The static island option omits 40 visual nodes owned by moving bodies, including the original player. The depth-dependent water shader falls back. The variant with actors retains additional screen- and time-dependent effects that cannot be transferred exactly. The larger MJCF visual count comes from clipping foliage silhouettes. Shading, color response and lighting differ across renderers. The USD replay adds a camera, lights and measured link transforms in a separate layer. It introduces no new robot collision bodies.

The transferable source archives exclude third-party game levels, generated scenes, policy weights and robot meshes. Review upstream asset terms before sharing a local scene or replay.
