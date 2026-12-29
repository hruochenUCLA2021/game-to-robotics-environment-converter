# Convert a game level and check a robot task

Start with a trusted imported project. Godot can run project code at import and instantiation. Use a reviewed copy and a fresh output path. Follow the [installation and policy setup](README.md#walk-the-doorway-with-go2) first. A robot is optional for conversion.

## From an existing map

```bash
project=/absolute/path/to/project
scripts/godot.sh --path "$project" --import
python -m grec --project "$project" --scene res://level.tscn \
  --preset go2 --out results/map
```

Look at `results/map/model/report.json` for skipped objects and approximations. `areas.json` lists regions with their node paths, layers, masks, shape references and available signal metadata. `scene.xml` and `scene.usdc` already contain the static environment. The normal export does not search for a floor. Requesting a route adds support and clearance measurements for a particular robot test.

`--preset go2` requires `--project` and selects `--mode surface --align-front --support-depth-mm local --usd-mesh auto --bake-csg --invisible-walls ignore`. Use [`--invisible-walls keep`](STATIC_SCENES.md#invisible-walls-and-passage-checks) to respect the game's original limits. A requested line uses native Godot support under the selected wall settings unless explicitly overridden or based on inferred visual geometry. With a cropped `--roi`, automatic backing is off. Explicit values override preset defaults. The effective values are in `run.json`. The preset does not freeze moving objects, request a route, load visuals, modify robot parameters or assign rewards.

### Choosing a collision representation

- `--support-depth-mm auto` considers a whole panel at a time. Only known one-sided fronts with upward normal component above 0.997 qualify. The top of a lower object might support another route. A conservative projected overlap leaves the 4 mm shell in place. A clear sheet may extend to 20 mm below the source plane. Incomplete coverage disables these changes.
- `local` can split a broad panel around those overlaps. It protects a rim and bounding regions, checks the resulting hull footprints and limits both local and scene-wide part counts. Overlapping lower edges slope away from internal seams. Read `auto_support.decisions` in the model report, including `parts` when present. The 20 mm depth is empirical. Keep checking reverse contacts and clearance below shelves. An explicit numeric depth bypasses the lower-passage guard.
- With `local` and `--usd-mesh auto` or `source`, compatible adjacent box proxies for separate closed triangle sources can overlap under their common top. They must share an entire edge, height interval, layer, friction and material origin. Each source must have only one box proxy. The original box nodes and partial or frozen inputs are left alone. The guard checks the combined footprint, limits rotation corrections to 1 μm per axis, and pads each horizontal half-extent by one float32 spacing to limit edge losses after mesh compilation. Check `box_seams` for per-box bounds and tolerances. Use `--support-depth-mm auto` for the whole-panel comparison.
- `--usd-mesh auto` keeps a verified multi-box cover when available. It can split deep mesh caps from the remainder. Other eligible collision meshes retain source triangles. Recheck actual PhysX contacts after changing partitions. See [geometry, materials and rendering](SCENE_FIDELITY.md).
- `--match-jolt-scales` applies only to frame-zero, explicitly Jolt projects and narrowly supported simple static bodies. For one compatible shape, the exporter uses a common radial scale for cylinders, a uniform scale for spheres or capsules and a corrected local offset. Review every adjustment and the original messages. Native route checks require the expected diagnostic identities and scales. The implementation is guided by [Godot's Jolt shape assembly](https://github.com/godotengine/godot/blob/master/modules/jolt_physics/objects/jolt_shaped_object_3d.cpp) and [Jolt scale helpers](https://github.com/jrouwe/JoltPhysics/blob/master/Jolt/Physics/Collision/Shape/ScaleHelpers.h).
- When there is no usable static collision, review `model/mesh_candidates.json` and use `--collision-mesh NavigationRegion3D/LevelMesh` only for a node that should really be solid. Supply exact paths, a single layer and surface mode. Inference rejects a hidden mesh, a mesh already under a physical body, or a descendant of a sensor. The native support reference is unavailable for this new solid.

## Try the included sensor scene

The small fixture contains a visual-only level, a static sensor with collision layer zero and a mask that monitors bit 1, and a character. Select the level mesh explicitly. The marker stays separate.

```bash
scripts/godot.sh --path tests/fixture --import
python -m grec --project tests/fixture --scene res://visual_only.tscn \
  --preset go2 --collision-mesh Level --target-area Collect \
  --suggest-route --static-visuals --out results/sensor
model=results/sensor/model
python -m research.walk "$model" --visuals --first-seed 1742 --trials 2 \
  --out results/sensor-run
python -m research.area_check "$model" results/sensor-run \
  --project tests/fixture --area Collect --out results/sensor-native
python -m grec.tasks "$model" results/sensor-run --out results/center.json
python -m grec.tasks "$model" results/sensor-run --body-report results/sensor-native \
  --first-entry-reward 1 --out results/whole.json
```

## Use the Village Dawn scene

In a trusted copy of [the tested level](https://github.com/Avocadough/zombie-village-run/blob/2bf95c86cccce995e927049909c1049a43ec57fd/Scenes/village_dawn.tscn), choose a trigger-only target and exclude the static location of a hazard. Replace the paths for other maps. The earlier study used a prepared static copy with gameplay scripts removed.

```bash
python -m grec --project "$project" --scene res://Scenes/village_dawn.tscn \
  --preset go2 --suggest-route --target-area Coin00 --avoid-area MovingSpikes \
  --robot-layer 1 --static-visuals --out results/task
model=results/task/model
python -m research.walk "$model" --out results/village-mj --visuals
scripts/walk_isaac.sh "$model" results/village-px --visuals

for backend in mj px; do
  run="results/village-$backend"
  python -m research.area_check "$model" "$run" --project "$project" \
    --area Coin00 --area MovingSpikes --out "$run-native"
  python -m grec.tasks "$model" "$run" --body-report "$run-native" \
    --first-entry-reward 1 --out "$run-score.json"
done
```

The route grid prefers a central target crossing. It tries axis-aligned lines and, if none work for a target, both diagonal directions. It also checks hand-specified lines. The start band covers the original ±0.12 m offset at 0.34 m above the support. The Go2 preset uses a 0.47 m radius. The maximum centre distance plus geom radius at reset is 0.461980 m for the current default and 0.451516 m for the legacy EPPL pose. The trial runner rechecks earlier Go2 target routes before starting. The earlier published task experiments used 0.46 m. A different robot or posture needs its own bound. The moving reference point is nominally 0.32 m above the floor. The exclusion rule uses swept conservative bounds over a ±0.30 m square and 0.56 m height. It does not guarantee clearance for every articulated pose.

### What counts as an entry

The default `grec.tasks` ledger tests the measured base point at 50 Hz against analytic boxes, spheres, capsules and cylinders. A target must start outside. A run that starts inside receives no credit, even after leaving and returning. Repeated visits earn at most one optional first-entry reward. Arrival and exclusion checks remain separate. The policy never receives the offline reward. `grec.events.PointTask` is available for generic online point events, with `reset()` between episodes.

The optional `research.area_check` command needs a fresh static export with its `run.json`, `source/` and trusted original project. It verifies the captured sensor index, shapes, transforms, masks and mesh buffers, reconstructs the 23 solid Go2 primitives at each recorded pose, and runs Godot [point and shape queries](https://docs.godotengine.org/en/stable/classes/class_physicsdirectspacestate3d.html). The game scene stays detached. In a private physics space a sensor copy is queryable even if the original's layer was zero. Selection uses the original monitoring flag and the intersection of its mask with the robot layer. The tool checks [Area3D](https://docs.godotengine.org/en/stable/classes/class_area3d.html) volumes, including native triangle surfaces that cannot be assigned an analytic interior. A body report must cover every requested area and match the exact model, layer, trajectory and raw overlap flags. An entry can occur earlier than the base point.

Results are sampled static intersections. The checks omit solver contact offsets, swept motion, signal ordering, script-driven movement and animation. Avoid equating an attraction sphere with an actual pickup. The original project can move a coin and score later on a second sensor.

### Use an exported map without the game project

Use the same Go2 model as for the trials. A portable model plus the trial folder is enough for the four supported analytic primitives. This command needs neither Godot nor a source snapshot.

```bash
python -m research.area_check "$model" results/village-px --standalone \
  --area Coin00 --area MovingSpikes --out results/portable
python -m grec.tasks "$model" results/village-px --body-report results/portable \
  --first-entry-reward 1 --out results/portable-score.json
```

The standalone path reconstructs each recorded pose and queries a separate collision-only model that never steps. Box pairs use the separating axis test. Other supported primitive pairs use [MuJoCo geometry distances](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-geomdistance) with native CCD enabled. The report records the engine that produced the trajectory separately from the geometry method. You can use the output with either replay command. A concave trigger still needs a native query. Neither method simulates pickup animation.

### Replay one continuous trial

```bash
MUJOCO_GL=egl python -m research.render_walk "$model" results/village-mj/trial_00.csv \
  --collect-target --body-report results/village-mj-native \
  --out results/body.mp4 --fps 50 --width 1920 \
  --distance 2.92 --end-distance 4.62 --lead .63 --lift .25 --elevation -28 --azimuth 108 --orbit -39 --fovy 50
python -m research.usd_replay "$model" results/village-px/trial_00.csv \
  --collect-target --body-report results/village-px-native --out results/body-replay \
  --distance 2.92 --end-distance 4.62 --lead .63 --lift .25 --elevation -28 --azimuth 108 --orbit -39 --fovy 50
"$ISAAC_PYTHON" -m research.render_usd results/body-replay/replay.usda \
  --out results/rtx.mp4 --width 1920 --fps 50 --subframes 4
```

Omit `--body-report` to switch visibility at the measured base entry. Omit both event flags to keep all artwork. Only visual meshes isolated under a single trigger-only target can disappear. In the RTX path, extra subframes settle the visibility change at a fixed pose. The timing and sampled joint values stay unchanged.

### Inspect contacts

Both walk commands support `--first-seed 1742 --trials 1` for a single initial state. Look at `contact_screen` in the trial summary as well as `status`. MuJoCo flags include downward normals, opposing contacts and single-point forces above ten robot weights. Review `first_downward` and `first_contact_pair` for foot and geometry IDs. The equivalent direction diagnostic is unmeasured on the Isaac side. MuJoCo alone accepts `--foot-contact firm` as an explicit comparison. It alters the foot parameters and can raise peak loads. The [paired measurements](evidence/route-tasks.md) use the default feet.
