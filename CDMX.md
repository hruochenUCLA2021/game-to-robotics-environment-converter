# From a WebGPU city to Go2 trials

[CDMX Eagle](https://github.com/nim442/cdmx-eagle/tree/ab1a4e010d7ec23682abaff2cd702c90ef5381af) is a browser flight game by nim442. Its [entry point](https://github.com/nim442/cdmx-eagle/blob/ab1a4e010d7ec23682abaff2cd702c90ef5381af/src/native/game.js) assembles the city in JavaScript. WebGPU and WGSL draw the scene. [Waterfront.blend](https://github.com/nim442/cdmx-eagle/blob/ab1a4e010d7ec23682abaff2cd702c90ef5381af/art/Waterfront.blend) contains six meshes. The complete city exists at runtime.

The experimental adapter reads static shapes from the [flight clearance structure](https://github.com/nim442/cdmx-eagle/blob/ab1a4e010d7ec23682abaff2cd702c90ef5381af/src/native/clearance.js). The separate guided-flight height grid inflates footprints, merges vertical gaps and returns zero over the lake. Feeding that grid directly to a ground robot could create invisible support.

## Capture from a trusted local build

1. Obtain the pinned source above and follow its [build notes](https://github.com/nim442/cdmx-eagle/blob/ab1a4e010d7ec23682abaff2cd702c90ef5381af/README.md#run-from-source). Use a local working copy you are comfortable running.
2. Copy [cdmx_capture.mjs](research/cdmx_capture.mjs) into the built site's root, next to its index.html. Serve the result on localhost and open it in a WebGPU browser.
3. After the city has appeared, call the helper from a local development page or its console.

```js
const {saveCover} = await import("./cdmx_capture.mjs")
await saveCover()
```

Save the resulting file outside the source tree or in the ignored results directory. Some headless Chromium builds in Linux rejected canvas imports at the WebGPU presentation step. On the local build only, adding `?review=buffer` to the page URL requests the game's [built-in offscreen mode](https://github.com/nim442/cdmx-eagle/blob/ab1a4e010d7ec23682abaff2cd702c90ef5381af/src/native/device.js). It can leave the visible canvas blank. Wait for `window.game?.ready` before collecting the data. The packaged JavaScript helper produced all 143,279 records in that mode and matched the original uncompressed data byte for byte.

The helper records one line per shape. It omits the changing query stamp. It does not package the renderer or the original art.

## Convert the canal street

From the converter environment, with the dump in `results/colliders.jsonl.gz`, run the following.

```bash
python -m research.cdmx_eagle results/colliders.jsonl.gz \
  --bounds -10 181 42 257 --route 13.53 248.8 1.6 13.53 190 \
  --out results/canal
python -m grec.audit results/canal
python -m research.walk results/canal --out results/canal-mujoco
python -m research.gait_check results/canal results/canal-mujoco --out results/canal-gait.json
scripts/walk_isaac.sh results/canal results/canal-isaac
```

Prepare the robot, policy and optional Isaac interpreter as described in [the walking guide](WALKING.md). A fresh output directory is required. The route starts on the game street beside the main canal. This is a prescribed corridor. The controller does not plan the journey.

- Bounds are `xmin zmin xmax zmax` in the game's Y-up system. Route coordinates are `start_x start_z ground_y end_x end_z`. The simulator uses `(x − centre_x, centre_z − z, y)`. The adapter assumes one scene unit per simulated metre. The [historical scale is artistic](https://github.com/nim442/cdmx-eagle/blob/ab1a4e010d7ec23682abaff2cd702c90ef5381af/art/REFERENCES.md).
- A selection retains whole intersecting shapes, including those crossing its boundaries. Each path names its source kind and record index. In the 52 × 76 selection, 666 shapes intersect the window. The 501 retained shapes comprise 331 boxes classified as walls or ground, 121 posts, 47 trunk segments and 2 beams. We exclude 25 foliage shapes, 40 shades, 47 cloth elements, 6 reed roof shapes and 47 goods. Contact friction is assumed to be 0.8.
- Geometry is static. The route screen checks occupancy even for excluded objects in the inquiry volume. The converter never inserts a lake plane. Boats, people, pickup scripts and visually animated details are outside this physical model.
- Optional `--surface-y 1.614` adjusts the top of the one original box that contains the entire corridor. A measurement of the near-detail floor vertices found a 14 mm discrepancy above the flight proxy at 72,916 of 72,943 samples. The other samples hit local details. The footprint and bottom remain unchanged. Use this option only after measuring the surface at the same version and location. The source dump is immutable. `report.json` records the original and corrected heights. Export to a second directory and simulate again.
- With more than 4,096 intersecting source records, the adapter automatically groups USD primitives into 64-unit tiles. Use `--tile-size` to set a different positive width. A crossing shape has one owner, determined by its centre. All groups remain loaded. An environment-only export needs no route. For a city-wide export, allow time for the MJCF reader and the independent per-shape audit.

## What was measured

At this revision a 2,400-unit half-width query of the static clearance grid returned 143,279 entries. The game registered 3,355 houses and 108 bridges. The render scene contains 512,208 permanent instances including different detail levels. Treat these as different counts.

In the raw street model, 15,141 vertical rays produced the same hit and miss classification in the original selected shapes, MuJoCo and CPU PhysX. There were 1,734 misses. Maximum hit distance error was under 0.106 mm. The corrected variant passed the same comparison against its adjusted shape set. Both variants reached the 58.8 m endpoint in all ten seeds per simulator. Rendering a robot in the original WebGPU city requires a separate visual bridge that consumes recorded link transforms.

### Whole-city load test

```bash
python -m research.cdmx_eagle results/colliders.jsonl.gz \
  --bounds -2000 -1500 2000 1500 --out results/city
```

All 143,279 source records intersect this window. The 111,055 accepted collision shapes span 493 USD groups. An explicit 64-unit build and the automatic selection generated identical shape records. The verified MJCF and USD each reopened with 111,055 shapes. Maximum checked geometry residuals were 0.000005 mm and 0.013428 mm, respectively. Reload accuracy measures serialization. It does not measure contact behaviour. The grouped build took about 20 minutes here including independent reload verification. An earlier flat USD hierarchy had still not saved its layer when the job stopped after more than 35 minutes. That interrupted observation is a lower bound.

The 501 raw canal shapes agree with their global equivalents after translating the local origin by (16, −219, 0) metres. With the whole static model loaded, all ten trials per simulator also reached the end of the same route. The largest paired arrival-time difference relative to the original street was 0.06 s. The test measures a single corridor. For a new route, export and verify its neighbourhood first.

[Per-trial results](evidence/cdmx-trials.csv) compare seeds 1701–1710. Each cell shows the median simulated arrival time over ten trials.

| Configuration | Static shapes | MuJoCo 3.9 | Isaac Sim 5.1, CPU PhysX |
|---|---:|---:|---:|
| Original street (`canal`) | 501 | 87.41 s | 79.20 s |
| Adjusted street (`aligned`) | 501 | 87.41 s | 79.21 s |
| Unadjusted city (`spatial`) | 111,055 | 87.41 s | 79.16 s |

The [canal film](media/README.md) uses the adjusted street, Isaac Sim and seed 1701. Replaying the link transforms in WebGPU adds no forces. The last recorded timestamp is 79.32 s. Displaying the final frame for 20 ms brings the film to 79.34 s.

The table’s `raw_delta_s` compares trials within each simulator to the original street for the same seed. `max_delta_cross_mm` compares lateral positions at 10 cm increments of forward progress. The maximum across the full-city comparisons was 0.38 mm in MuJoCo and 25.35 mm in PhysX. The last two columns count zero-foot and single-foot loading in the [cruise window](WALKING.md#paired-measurements) at 50 Hz.

Author and upstream asset notices are in [CDMX Eagle credits](https://github.com/nim442/cdmx-eagle/blob/ab1a4e010d7ec23682abaff2cd702c90ef5381af/CREDITS.md). This repository contains the adapter, numerical checks and documentation. Obtain upstream assets and weights separately.
