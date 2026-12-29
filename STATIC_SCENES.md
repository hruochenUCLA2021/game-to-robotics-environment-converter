# Static scenes and contact checks

Use the [installation instructions](README.md#convert-the-included-godot-scene) first. The commands below run from the repository root. Keep each output in a new directory. Only import or instantiate trusted projects. Godot can run code during import and instantiation even when the main scene stays outside the running tree.

## Start with the authored geometry

```bash
python -m grec --project tests/fixture --scene res://support.tscn --out results/pad
python -m grec.audit results/pad/model
```

The pad has a solid floor and a suspended marker. The export contains one collider, one area record and no proposed route. The main command can also consume a detached snapshot with `--snapshot results/pad/source`. A snapshot contains mesh buffers, node transforms and shape records. Reusing one avoids launching Godot. Texture export and live Godot queries require the original imported project.

The optional `--visuals` path keeps a shared mesh's material separate from [per-surface and per-instance overrides](https://docs.godotengine.org/en/stable/classes/class_meshinstance3d.html#class-meshinstance3d-method-get-active-material). It can extract embedded ImageTexture albedos as well as supported external files. Inspect `model/appearance.json` for `embedded_albedos`, `missing_textures` and `shader_fallbacks`. Shader programs, lighting and gameplay animation stay in Godot.

The static selection uses enabled StaticBody3D shapes and supported equivalents on the chosen collision layer bitmask. The default is 1. Collision masks are recorded for inspection. The generated worlds use static robot contacts and gravity of 9.81 m/s². They do not recreate the project's entire layer matrix, gravity rules, bounce or game scripts. An explicit physics material supplies the friction value when captured. Otherwise the fallback is 0.8.

GridMap cells use the cell coordinates, orientation and scale, followed by the item's **separate** mesh and shape transforms. An art-only tile stays visual. An item can have several physical shapes even with no visible mesh. This follows the [GridMap implementation](https://github.com/godotengine/godot/blob/4.7-stable/modules/gridmap/grid_map.cpp#L669-L704) and [MeshLibrary shape pairs](https://docs.godotengine.org/en/stable/classes/class_meshlibrary.html#class-meshlibrary-method-get-item-shapes). Navigation meshes and baked rendering effects are outside this export.

See [source geometry and visual transfers](SCENE_FIDELITY.md) for the optional native CSG pass, direct USD triangle faces, material baking, static capture of selected moving shapes and continuous Go2 replay.

## Invisible walls and passage checks

Godot levels can have a floor that extends beyond an invisible boundary. A plain static export preserves the boundary. The Go2 preset defaults to `--invisible-walls ignore`. To keep all active boundaries on the selected layers, use `--invisible-walls keep`. You can instead repeat `--ignore-wall SHAPE_PATH` to remove only specific shapes. Use paths relative to the scene root. The [yard example](README.md#choose-which-invisible-walls-to-keep) runs without robot assets.

- Automatic selection checks active static `CollisionShape3D` nodes. A `WorldBoundaryShape3D` qualifies when its plane is vertical in world coordinates, its body has no visible model in its subtree and the shape has no visible mesh ancestor. Floor planes, ceilings, slopes and ordinary unmarked boxes stay in place. Visuals in unrelated branches can be difficult to associate with their colliders. Review the list.
- To identify a boundary yourself, tag the shape with the Godot group `grec_invisible_wall` for use with `ignore`, or give its exact path to `--ignore-wall`. Either can select a vertical plane or an upright thin box even when its body also has artwork. The box's shortest axis must be horizontal and at most half the length of either other axis. Only select game barriers. The visual-only `single-floor` mode does not accept wall options.
- Inspect `wall_mode` and `ignored_walls` in `run.json` and `invisible_walls.decisions` in `model/report.json`. An intentional omission is labeled `ignored_wall`. Keep `model/ignored_walls.json` with the model when present. Native queries validate the selected shapes and disable only those instances in a temporary copy. The source project and shared shape resources stay unchanged.
- Check ground and obstacles beyond a removed boundary. Route screening also checks the torso centerline against closed, visible CSG solids with collision enabled when walls were removed. Open meshes, arbitrary game scripts and reachability from the spawn still need review.

For the yard, keep the west limit and open only the east exit by passing `--ignore-wall Limits/East --ignore-wall Panels/GameLimit`. The trigger and the floor stay active. To check a route without relying on the automatic choice, supply start X, Y, Z, heading in degrees and length in metres.

```bash
python -m grec.passage --project examples/ledge --scene res://yard.tscn \
    --model results/yard-ignore/model --route 0 0 0 0 6 --out results/yard-line
python -m grec.stance --project examples/ledge --scene res://yard.tscn \
    --model results/yard-ignore/model --route 0 0 0 0 6 --out results/yard-stance
```

These checks use an imported, trusted project and a full static export of the same scene. Without `--route` they use the saved eligible line. `passage.json` compares the original Godot scene with MuJoCo and, if you supply `--isaac-python /path/to/isaac/bin/python`, Isaac Sim 5.1 CPU PhysX. It samples sphere clearance and three support rays every 0.125 m, including the endpoint. When walls are omitted, `after_wall_filter` separately compares the adjusted Godot copy with the same target measurements. Use `--require-open` for the original or `--require-selected-open` for the selected limits. A blocked or unsupported line returns status 2 under the chosen requirement.

Read the overlap flag before interpreting support heights. At the center of the yard's `Panels/GameLimit` box, all three engines report a blocked station. A ray starting inside that box can return zero distance in PhysX, shown as a 0.18 m offset in the report. This reading does not indicate a step in the floor. Compare `labels_agree` for the route and `station_bits_agree` for individual overlap and support flags.

`stance.json` checks the projected Go2 foot centers at the starting pose against Godot and MuJoCo. It records a possible forward shift without changing the original route. Verify clearance and run the controller before relying on a shifted start.

For complex scenes, add `--repair-static` to an uncropped, static Go2 conversion to try layer selection, CSG recovery and surface repairs. An explicit `--layer` takes priority. Review the reported recoveries. Add `--hollow-csg` only when you intend to replace eligible large closed CSG boxes with 20 mm skins. Check both sides of each panel.

## Choose the collision representation

| Mode | Suitable input | What to check |
|---|---|---|
| `layered` (default) | Authored static levels | Preserves primitives, tries closed orthogonal solids, bounded layer decomposition and indexed height grids. Remaining per-component hulls can close gaps. Inspect `mesh_warnings`. |
| `surface` | An open ground or building mesh whose hull would enclose free space | Uses the same recognized solid and terrain paths. Other open surfaces become convex panels. A 4 mm shell extends 2 mm to each side. Check contact seams and simulation cost. |
| `components` | Earlier comparison method | One hull per connected component, with thin prisms for planar fragments and special handling for supported terrain and baked CSG. |
| `hull` | Diagnostic baseline | A single enclosing hull can block doors. |
| `coacd` | Approximate decomposition | Verify flatness and small gaps. A successful decomposition can still alter contact. |
| `primitive-repair` | Simple missing primitives and ramp proxies over regular steps | Inspect `changes` before accepting the repair. |
| `single-floor` | A visual scene with no usable colliders | Explicitly reconstructs one horizontal layer and local barriers from visual geometry. Use a small `--xy-bounds X0 Y0 X1 Y1`. |

The default USD setting `--usd-mesh triangles` writes the actual **exported** static proxies using the [OpenUSD mesh approximation token](https://openusd.org/release/api/class_usd_physics_mesh_collision_a_p_i.html) `none`. This avoids fitting a second hull in the USD client. It cannot restore a cavity already filled during conversion. Use `--mode components --usd-mesh convex-hull` to compare the earlier representation. Heightfields still use triangles in USD.

Layer decomposition requires a consistently wound, watertight component. It checks the shape in the collider's local axes, tests section volume and supporting planes, and verifies the union of any split outline including holes. Limits include 64 levels, 96 parts per component and a 0.5 mm side-face test. An unverified component stays visible in the diagnostic report. An indexed terrain patch must have a gently sloped, single-valued surface and recoverable grid connectivity. Grid fitting allows at most 6 mm or 5% of the spacing per axis, whichever is smaller. Each tile records its maximum horizontal shift. The converter retains the original triangle diagonals and empty cells.

For surface mode, each processed open component is limited to 12,000 triangles and 4,096 panels. A limit error appears under `issues` and can leave a collider out of the model. Subdivide the input when necessary. The optional `--support-depth-mm 20` backs near-horizontal, upward-facing open panels downward from their fitted face. This changes clearance **below** that face. Inspect passages under overhangs. Vertical walls, downward-facing sheets, solid boxes and recognized heightfields do not receive this backing. The 20 mm value comes from the Go2 experiments. Recheck it for the intended scene and controller.

### Open terrain with decorative foliage

For a trusted imported level with a large open collision mesh, first try the surface representation. In the following example the original player path is `Player`. Inspect the source path and clearances before using the optional backing. Sizes are in millimetres for this option only.

```bash
python -m grec --project "$project" --scene res://main.tscn --out results/islands \
  --mode surface --support-depth-mm 20 --visuals \
  --route-source godot --spawn-route Player
```

For a new scene, first inspect a plain export. Compare both models with the same native ray probes. See the [fixed tests and follow-up experiments](evidence/static-scenes.md).

## Read the export and route results separately

| File | Meaning |
|---|---|
| `run.json` | `export_status=verified` describes a successful reload and comparison of both files with their geometry records. `status=review` requests inspection. Read `notes` even when the command exits successfully. |
| `model/report.json` | `collision_decisions` tracks source shapes, layer decisions and output IDs in the authored modes. `approximations`, `mesh_warnings` and `issues` record simplifications, possible fill and skipped inputs. |
| `model/scene.xml`, `scene.usdc`, `shapes.json` | The two static collision scenes and the shared proxy set used for MJCF. |
| `model/usd_meshes.json` | In source mode, original triangles, side flags and the mapping between groups of MJCF parts and USD shapes. |
| `model/appearance_audit.json` | Visual model hashes, reload checks, material bindings and collision counts for both presentation layers. |
| `model/audit.json` | Reload checks on transforms, dimensions, materials, topology and hashes. Runtime contacts need separate tests. |
| `model/areas.json` | Whole-snapshot area index before layer or ROI filtering. Includes source collider indices, paths, enabled state, layers, masks, groups, observable connections and supported analytic volumes. |
| `model/route_check.json`, `samples.npz` | Results for a checked line, including raw visual measurements, recovered support, affected rays, MJCF support and body clearance. Samples are height differences from the requested ground. |
| `proposal/`, `reference/` | Candidate attempts, spawn metadata when applicable, and raw input/output for requested Godot queries. |

The CLI leaves `route_status=not_requested` on a plain export. A requested route can be `eligible`, `rejected`, `unavailable` or `not_run` if an earlier step failed. Only an eligible route produces `model/route.json`. The walking runner checks that the saved route and model match the recorded checks.

```bash
python -m grec --snapshot results/pad/source --out results/line --route -3 0 2 0 6
python -m grec --snapshot results/pad/source --out results/auto --suggest-route
python -m grec --project tests/fixture --scene res://native.tscn \
    --spawn-route Pilot --route-source godot --out results/from-player
```

- `--route` specifies X, Y, ground Z, yaw in degrees and length in metres. The straight, level check uses a 0.60 m strip and a 30 mm height tolerance. Lengths under 3 m are rejected. The input cap is 200 m.
- `--suggest-route` searches up to six upward-facing levels in a bounded visual grid. A suggested line can lie outside the intended task. Limit the search with `--xy-bounds`. For a global grid over four million cells, a suggestion can search up to four local windows around actors and collision geometry. Check `proposal/report.json` for the sampled bounds. An oversized explicit search still leaves verified models available. `--roi X0 Y0 Z0 X1 Y1 Z1` selects overlapping model shapes and also bounds automatic search. It does not cut a collider into pieces.
- `--spawn-route` uses the only CharacterBody3D or an exact node path such as `Player`. It searches for a straight segment through the spawn. The spawn can be in the middle of that segment. With visual support, the original character is excluded only from this route analysis.
- The usual check keeps the visible scene intact. It recasts rays intercepted by a visual underneath a confirmed trigger-only Area3D. A disabled, ambiguous or mixed subtree does not get this exemption. The body check still uses every selected solid. A trigger over a gap cannot supply support.
- With `--route-source godot`, the checker loads the trusted scene again, measures physical support, probes upwards and along the body corridor, and compares the result with MJCF. Visual differences stay in the output and can trigger review. The spawn search also uses native collisions. Suggestions first use visible geometry. When that search has no accepted route, the Godot reference mode can also propose lines from topmost collision hits and screen them against the source. A geometrically valid floor need not be reachable from a spawn. The source check can fail if the project reports loading errors. Confirm repeatability if using `--frames` with procedural scenes.

## Reuse a region as a task

Ordinary export creates no reward. The example below uses the separately prepared Go2 model and policy from [the walking experiment](README.md#walk-the-doorway-with-go2).

```bash
python -m research.walk results/line/model --out results/walk-pad
python -m grec.events results/line/model --area Beacon \
    --trace results/walk-pad/trial_00.csv --first-entry-reward 1 \
    --out results/marker.json
```

The trace needs increasing `t` values and an `x,y,z` point in world metres. In Python, pass the parsed area index and an exact path to `grec.events.PointTask`, call `step(xyz)` for each observation, and call `reset()` at episode boundaries. The default reward is zero. A positive or negative value is applied once at the first outside-to-inside transition. Starting inside yields `initial_inside` without payment. A sampled base point may miss a fast crossing or an overlap with a foot. Queries require a known monitoring state, a matching robot layer and eligible sphere, box, cylinder or capsule volumes. Shape groups are queried as a union. Unsupported active shapes raise an error, including an unmodelled concave pickup. A nearby attraction radius and the pickup event remain separate.

## Check runtime contacts

```bash
python -m research.drop_probe results/pad/model --at 0 0 4 --expected-z 2 --out results/drop
python -m research.ray_check results/pad/model --project tests/fixture \
    --bounds -5 -2 -1 5 2 3.6 --count 2048 --out results/rays
```

The probe adds a 1 kg sphere in memory for 1,000 steps of 2 ms. The independent expected height is used only for scoring. Review the final bottom height, lateral drift and vertical motion during the last 0.2 s. To test CPU PhysX with an existing Isaac Sim 5.1 environment, set `ISAAC_PYTHON` to its interpreter and run the same drop command using `"$ISAAC_PYTHON" -m research.drop_probe ... --backend isaac` in that environment. Use a new output path. For the three-way ray test keep the converter Python and add `--isaac-python "$ISAAC_PYTHON"`.

Ray tests measure first contacts on finite line segments. `--queries` accepts a JSON list of start/end point pairs in metres. By default the comparison counts missing hits, extra hits and offsets above 10 mm. Starting inside geometry can change ray behavior. `start_breakdown` flags potential overlaps without removing them from the total. Tests at a few locations cannot establish validity across an entire game.
