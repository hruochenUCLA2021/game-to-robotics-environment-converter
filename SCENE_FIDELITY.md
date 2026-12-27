# From game collision to a robot replay

The default conversion reads the authored static physics. It works without a robot, renderer, spawn or route. The examples here enable extra passes independently. Use a fresh destination for each run. Import only trusted Godot projects, since their plugins and scripts may execute. The [setup instructions](README.md#convert-the-included-godot-scene) cover the Python environment, `GODOT_BIN` and the included fixture.

For a first attempt on a game level, see [the optional Go2 preset and static trigger workflow](AREA_TASKS.md). It combines CSG evaluation, local support and automatic USD grouping. The individual options below are useful for reproducing the earlier experiments.

## Choose the source geometry

| What the level contains | Option | What to verify |
|---|---|---|
| Boolean doors, tunnels or ramps | `--bake-csg` | Only roots with `use_collision` become solids. Check missing operands, volume checks and door clearance. |
| Open triangle surfaces | `--mode surface --align-front` | For a known one-sided sheet, the exposed face stays at the measured position. The 4 mm proxy extends behind it and still blocks reverse travel. |
| Foot penetration on horizontal sheets | `--support-depth-mm 20` in surface mode | Experimental backing below upward open sheets can narrow passages below a bridge. Check both levels. |
| Physics authored as concave triangles | `--usd-mesh source` | USD can use the original triangle winding while MJCF retains convex solids. Check both backends independently. |
| A platform or movable crate needed at its captured pose | `--freeze-bodies animatable`, `rigid` or `both` | Explicitly represents selected AnimatableBody3D or RigidBody3D shapes as fixed obstacles. Test initial overlaps. The animation, mass, applied forces and joints are outside this mode. |
| A pickup or trigger | No extra flag | Inspect `areas.json`. Area3D shapes stay outside the solids. Choose a reward explicitly in the [event tool](STATIC_SCENES.md#reuse-a-region-as-a-task). |

```bash
python -m grec --project tests/fixture --scene res://booleans.tscn \
    --bake-csg --usd-mesh source --visuals --out results/gate
python -m grec --project tests/fixture --scene res://moving.tscn \
    --freeze-bodies both --static-visuals --route-source godot \
    --route 4.5 0 0 0 3 --out results/fixed
```

The detached CSG pass copies the native boolean operands into a temporary tree. It keeps the gameplay hierarchy detached. A path extrusion referring to an external node requires separate handling. With `--frames`, the trusted project runs and the capture uses its live result. Unverified boolean solids are reported as issues. The source-mesh option never brings back an excluded trigger, an unsuccessful decomposition or pieces removed by a partial ROI selection.

### How the two outputs correspond

`shapes.json` describes the complete MJCF collision set. With the usual `--usd-mesh triangles`, the same proxies supply the USD triangles. With `source`, `usd_meshes.json` records each eligible source collider, original triangles, replacement MJCF IDs, direction setting and USD prim IDs. The converter checks all source IDs and both output counts separately. It never edits the source mesh to create the MJCF backing. Inspect `report.json → usd_source.retained_proxies` for partial crops, degenerate meshes or old snapshots missing a direction flag.

Godot's [backface setting](https://docs.godotengine.org/en/stable/classes/class_concavepolygonshape3d.html#class-concavepolygonshape3d-property-backface-collision) matters for collision. The exporter converts clockwise winding to USD right-handed winding and accounts for reflected transforms. It writes a reverse copy only for two-sided collision. A separate test found that changing the USD rendering property `doubleSided` alone left PhysX rays and spheres free to pass through from the back.

In `--usd-mesh source` mode a closed convex mesh with a single MJCF proxy and at most 128 source triangles stays together. For other meshes, near-level triangles with less than 1 mm variation are grouped by height rounded to 1 cm. Other source faces are divided along the widest centroid axis into groups of at most 128 original triangles. This grouping does not quantize vertices. A flat deck may have more than 128 faces. Boundaries can influence a solver, so repeat the contact checks after changing a level.

The automatic USD mode can instead retain a verified multi-box cover. It limits the compact single-mesh shortcut to 2 m of vertical extent, based on [a PhysX material-face-index probe](evidence/route-tasks.md). This setting is a heuristic.

## Bake material channels

```bash
python -m grec --project tests/fixture --scene res://bake.tscn \
    --bake-materials --bake-size 256 --static-visuals --out results/colors
```

New snapshots also supply a linear tint for USD from the Godot base color. This follows Godot's [source color treatment](https://docs.godotengine.org/en/stable/tutorials/shaders/shader_reference/shading_language.html) and the [USD Preview Surface specification](https://openusd.org/release/spec_usdpreviewsurface.html). The texture sampler handles sRGB textures separately. The classic MuJoCo colors and the baked channels keep their earlier paths. Lighting and display transforms still vary by engine.

- `--visuals` captures supported static meshes and ordinary base textures. The original headless conversion remains available.
- `--bake-materials` implies visuals and runs a second native Godot Forward+ pass. Use a Vulkan-capable host with a display or a working virtual X display. For `--frames`, the trusted level runs again. Mesh identity, original triangle positions and winding are checked before using a baked surface.
- `--bake-size` sets the longest edge of each atlas, from 64 to 4096 pixels. The default is 1024. Instances sharing a mesh, surface and material can reuse one atlas.
- `--static-visuals` skips art owned by moving bodies, including the old player. It retains art under body classes explicitly frozen for this conversion. The original capture, trigger records and visual route comparison remain available.

The [Godot UV2 pass](https://docs.godotengine.org/en/stable/classes/class_renderingserver.html#class-renderingserver-method-bake-render-uv2) supplies static color and alpha. USD also receives occlusion, roughness, metallic and available emission. Shader-based deformation, screen/depth effects, procedural lighting and tangent-space normal reconstruction are outside the transfer. Vertex time can be fixed at zero. World-dependent values can differ on a local mesh. Check `model/appearance.json` for each material, affected instances, limitations and fallback reasons. When the render pass is unavailable the converter keeps the standard visual fallback and reports the problem.

For supported constant alpha cutoffs, the classic MuJoCo renderer needs a geometric silhouette. The exporter clips **only visual faces** against the opaque UV region, simplifying contours by 0.75 texel. This can increase the visual triangle count substantially. Continuous opacity can still look opaque. Compare `triangles`, `mjcf_triangles` and `mjcf_cutout_fallbacks`. All added MJCF visual geoms have zero contact masks. The USD presentation hides the collision layer and keeps its physics enabled.

## Verify the route and run a policy

The outdoor example in the [README](README.md#convert-an-outdoor-level-with-a-robot-route) uses the original Godot scene for final support queries. An oversized global suggestion searches a bounded set of windows and records them in `proposal/report.json`. A manual `--xy-bounds` remains authoritative. Without a usable visual proposal, only the Godot reference option can try a line from collision hits. Floor selection never changes the exported geometry. A route still needs native support, clear overhead and matching MJCF heights. With original USD triangles, a separate geometric test checks the triangle fronts and shared support shapes before runtime PhysX tests.

Use the [Go2 setup](README.md#walk-the-doorway-with-go2) to prepare the local robot and policy. Give each rollout a new destination. Only proceed with an eligible route.

```bash
model=results/outdoor/model
python -m research.walk "$model" --out results/mj --visuals
scripts/walk_isaac.sh "$model" results/physx --visuals
```

`--visuals` checks `appearance_audit.json` and the runtime asset hashes before loading `with_visuals.xml` or `with_visuals.usda`. Omit it for the physics-only pair. The CPU tests use a small Kit configuration and Isaac Sim 5.1. The single-robot benchmark sets the PhysX worker count to zero by default. Set `GREC_PHYSX_THREADS` to a non-negative integer to test local performance. Check process exit, the completed trial list and recorded foot forces.

## Replay actual motion

The controller logs world position, orientation and all twelve joint angles at 50 Hz. The renderer uses the recorded poses directly. Camera motion alone is smoothed. The camera parameters below were checked on the island route. Other levels can obstruct that view.

```bash
MUJOCO_GL=egl python -m research.render_walk "$model" results/mj/trial_00.csv \
    --out results/walk.mp4 --width 1920 --fps 50 --azimuth 135 --orbit 70 \
    --elevation -22 --distance 1.68 --end-distance 1.38 --lead .06 --lift .05 --fovy 50
python -m research.usd_replay "$model" results/physx/trial_00.csv --out results/replay
"$ISAAC_PYTHON" -m research.render_usd results/replay/replay.usda \
    --out results/rtx.png --at 2 --width 1600
"$ISAAC_PYTHON" -m research.render_usd results/replay/replay.usda \
    --out results/rtx.mp4 --width 1920 --fps 50 --subframes 4
```

The MuJoCo and Isaac RTX renderers both accept PNG with an optional `--at` time in seconds or a whole-take MP4 using FFmpeg with libx264. Native RTX rendering requires a compatible GPU. Shaders can take several minutes to compile on first use. To compare dynamics with identical rendering, give `research.render_walk` the Isaac CSV as well.

Open `replay.usda` at 50 time codes per second and select `/World/Walk/Camera`. A sky, directional sun and camera fill light keep the robot legible under trees. The replay is a separate visual layer with no added robot collision body. Keep the relative paths to `motion.usdc` and the exported model. Asset terms for the game and robot still apply when sharing generated scenes.

See [the paired validation results](evidence/scene-fidelity.md) for the maps, controller, reference settings and limitations.
