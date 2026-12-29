"""Export a trusted, imported Godot 4 scene to static MJCF and USD with an audit trail."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .areas import area_index
from .audit import audit
from .convert import (
    DEFAULT_MODE,
    FREEZE_OPTIONS,
    STATIC_MODES,
    USD_MESH_MODES,
    convert,
    export,
    support_depth,
)
from .primitives import proposed
from .scene import Snapshot, write_json
from .verification import USD_SOURCE_MODES
from .walls import add_options

ROOT = Path(__file__).resolve().parents[1]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    add_options(p)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--project",
        type=Path,
        help="Path to an imported project (may execute project scripts)",
    )
    src.add_argument(
        "--snapshot",
        type=Path,
        help="Reuse a GREC snapshot containing scene.json and buffers.bin",
    )
    p.add_argument("--scene", help="res://... file for --project")
    p.add_argument(
        "--match-jolt-scales",
        action="store_true",
        help="Apply Jolt scale rules to supported single-shape static bodies and retain the diagnostics.",
    )
    p.add_argument(
        "--collision-mesh",
        action="append",
        default=[],
        metavar="NODE_PATH",
        help="Explicitly infer a one-sided static collider from this visible MeshInstance3D. "
        "Use an exact node path per mesh, a single layer and surface mode.",
    )
    p.add_argument(
        "--preset",
        choices=["go2"],
        help="Static game maps for Go2. Evaluate CSG, keep USD source faces, "
        "use front-aligned surface proxies with guarded backing and check any requested route in Godot. "
        "Does not create a route or modify the robot.",
    )
    p.add_argument(
        "--bake-csg",
        action="store_true",
        help="Evaluate native CSG operands in an isolated stage. With --frames, use the live CSG result.",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=0,
        help="Opt into runtime generation for this many physics frames",
    )
    p.add_argument("--out", type=Path, required=True, help="New or empty output folder")
    p.add_argument(
        "--mode",
        choices=(*STATIC_MODES, "primitive-repair", "single-floor"),
        default=DEFAULT_MODE,
        help="Use layered (default) for static solids, surface for open meshes, or components for the earlier per-part hull method.",
    )
    p.add_argument(
        "--layer", type=int, default=None, help="Godot collision bitmask (default 1)"
    )
    p.add_argument(
        "--repair-static",
        action="store_true",
        help="Try guarded recovery of unrepresented static collisions. Explicit layer masks always win.",
    )
    p.add_argument(
        "--hollow-csg",
        action="store_true",
        help="Experimental. Preserve large single Godot CSG box interiors using 20 mm skins. Check both sides.",
    )
    p.add_argument(
        "--whole-grid-control",
        action="store_true",
        help="Research control. Allow a recovered thin lattice to fill the volume down to its lowest point.",
    )
    p.add_argument(
        "--freeze-bodies",
        choices=FREEZE_OPTIONS,
        help="Explicitly include selected AnimatableBody3D or RigidBody3D colliders as static snapshots. No motion, gravity or animation.",
    )
    p.add_argument(
        "--support-depth-mm",
        type=support_depth,
        help="Surface mode. Use a positive depth, auto for 20 mm under clear one-sided panels, or local to also split broad panels around possible lower passages.",
    )
    p.add_argument(
        "--align-front",
        action="store_true",
        help="In surface mode, place the 4 mm panel behind a known one-sided front face. The solid still collides from both sides.",
    )
    p.add_argument(
        "--route-source",
        choices=("visual", "godot"),
        default="visual",
        help="Require visual support or explicitly query the trusted Godot physics world. Both check the exported collisions.",
    )
    p.add_argument(
        "--usd-mesh",
        choices=USD_MESH_MODES,
        default="triangles",
        help="Use shared proxies (triangles), eligible source triangles (source), "
        "source triangles with horizontal partitions and verified multi-box covers (auto), or legacy convex-hull.",
    )
    p.add_argument(
        "--roi", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1")
    )
    p.add_argument(
        "--visuals",
        action="store_true",
        help="Export static meshes and supported albedo textures",
    )
    p.add_argument("--visual-roi", type=float, nargs=6, help="Override visual crop box")
    p.add_argument(
        "--static-visuals",
        action="store_true",
        help="Implies --visuals. Omit artwork owned by moving bodies from the presentation layer. Retain the captured tree and collision decisions.",
    )
    p.add_argument(
        "--bake-materials",
        action="store_true",
        help="Implies --visuals. Run a separate Godot Forward+ pass on the trusted project to bake static shader colors.",
    )
    p.add_argument(
        "--bake-size",
        type=int,
        help="Longest atlas edge, 64 to 4096 pixels (default 1024)",
    )
    p.add_argument(
        "--xy-bounds",
        type=float,
        nargs=4,
        help="Limit --suggest-route or single-floor reconstruction in X/Y metres, Z up",
    )
    p.add_argument(
        "--target-area",
        metavar="PATH",
        help="Require a nominal base entry into this exact Area3D path. No automatic reward.",
    )
    p.add_argument(
        "--avoid-area",
        action="append",
        default=[],
        metavar="PATH",
        help="Keep the route away from a static Area3D. Repeat for multiple regions.",
    )
    p.add_argument(
        "--robot-layer",
        type=int,
        help="Robot bitmask for matching selected area masks (default 1).",
    )
    routes = p.add_mutually_exclusive_group()
    routes.add_argument(
        "--route",
        nargs=5,
        type=float,
        metavar=("X", "Y", "Z", "YAW_DEG", "LENGTH_M"),
        help="Check a straight, level route",
    )
    routes.add_argument(
        "--suggest-route",
        action="store_true",
        help="Try upward-facing levels and check a straight route on the exported model",
    )
    routes.add_argument(
        "--spawn-route",
        nargs="?",
        const="",
        metavar="CHARACTER_PATH",
        help="Request a route through the single CharacterBody3D or an exact scene node path",
    )
    return p


def check_route(args, snap, out, roi, candidate, record, notes):
    from .route import check_flat
    from .support import RouteUnavailable, suggestion_candidates

    model = out / "model"
    attempts = []
    windows = []
    reference = None
    task = None
    if args.target_area or args.avoid_area:
        from .area_route import AreaRoute

        task = AreaRoute(
            model / "areas.json",
            args.target_area,
            args.avoid_area,
            args.robot_layer or 1,
            go2_start=args.preset == "go2",
        )
    if args.route_source == "godot":
        from .godot_query import GodotQuery

        reference = GodotQuery(
            args.project,
            args.scene,
            out / "reference",
            args.layer,
            args.frames,
            freeze_bodies=args.freeze_bodies,
            scale_adjustments=record.get("jolt_scale_adjustments"),
            wall_file=model / "ignored_walls.json"
            if record.get("ignored_walls")
            else None,
        )
    try:
        if args.spawn_route is not None:
            from .anchor import propose_at_spawn

            if reference is not None:
                anchor = reference.through_actor(
                    snap, args.spawn_route, model, out / "proposal", roi
                )
            else:
                snap, _, anchor = propose_at_spawn(
                    snap.root,
                    model,
                    out / "proposal",
                    actor_path=args.spawn_route,
                    roi=roi,
                )
            record["spawn_actor"] = anchor["actor"]
            lines = [(anchor["candidate"], {"selection": "spawn"})]
        elif args.route:
            lines = [(args.route, {"selection": "manual"})]
        elif args.mode == "single-floor":
            lines = (
                [(candidate, {"selection": "single-floor"})]
                if candidate is not None
                else []
            )
        else:
            lines = suggestion_candidates(
                snap,
                xy_bounds=args.xy_bounds,
                roi=roi,
                shapes=json.loads((model / "shapes.json").read_text()),
                windows=windows,
                collision_model=model if reference is not None else None,
                task=task,
            )
        for line, info in lines:
            if line[-1] > 200:
                raise RouteUnavailable(
                    "Suggested line exceeds 200 m. Restrict the search with --xy-bounds."
                )
            result = check_flat(snap, model, line, reference=reference, task=task)
            attempts.append(
                {
                    "route": line,
                    "selection": info["selection"],
                    **(
                        {"window_seed": info["window_seed"]}
                        if "window_seed" in info
                        else {}
                    ),
                    **(
                        {"xy_bounds": list(info["xy_bounds"])}
                        if info.get("xy_bounds") is not None
                        else {}
                    ),
                    "reasons": result["reasons"],
                    **(
                        {"closed_csg_interiors": result["closed_csg_interiors"]}
                        if result.get("closed_csg_interiors")
                        else {}
                    ),
                }
            )
            if result["eligible"]:
                if info["selection"] == "collision_rays":
                    notes.append(
                        "Proposed from topmost collision hits and checked in Godot. Check reachability from a real spawn."
                    )
                break
        if not attempts:
            if task is not None:
                raise RouteUnavailable(
                    "No straight route met the selected Area3D conditions. Check region height, mask and clearance."
                )
            raise RouteUnavailable(
                "No straight route with enough clearance. Try --xy-bounds or supply --route."
            )
    except RouteUnavailable as exc:
        record["route_status"] = "unavailable"
        notes.append(str(exc))
    else:
        record["route_eligible"] = result["eligible"]
        if result.get("thin_supports"):
            count = sum(h["samples"] for h in result["thin_supports"])
            notes.append(
                f"{count}/{result['n']} support samples hit 4 mm panels. Check downward foot normals in MuJoCo before trusting arrivals."
            )
        if task is not None:
            record["area_task"] = result["area_task"]
            notes.append(
                "Static Area3D task. Check actual base entries after the rollout. No scripts or rewards are enabled."
            )
        record["route_status"] = "eligible" if result["eligible"] else "rejected"
        if not result["eligible"]:
            notes.append("Flat route rejected. See model/route_check.json.")
            if reference is None and all(
                reason.startswith("support_visual_") for reason in result["reasons"]
            ):
                notes.append(
                    "Visual support needs review. To compare the original collision world, use --project with --route-source godot."
                )
        if reference is not None and not result["visual_support_ok"]:
            notes.append(
                "Visual support differs or is missing. Godot collision was selected for this route. Inspect model/route_check.json."
            )
    if args.suggest_route or args.spawn_route is not None:
        if windows:
            record["search_windows"] = windows
            notes.append(
                "The global route grid was too large. Only sampled local windows were searched. The exported model is unchanged."
            )
        write_json(
            out / "proposal/report.json",
            {
                "status": record["route_status"],
                "attempts": attempts,
                **({"search_windows": windows} if windows else {}),
            },
        )


def main():
    p = parser()
    a = p.parse_args()
    if a.preset == "go2":
        if not a.project:
            p.error("--preset go2 requires an imported Godot project")
        # Resolve defaults once, then parse the original options so explicit
        # mesh, depth and route-source selections are independent of order.
        p.set_defaults(
            mode="surface",
            align_front=True,
            support_depth_mm=None if a.roi else "local",
            usd_mesh="auto",
            bake_csg=True,
            route_source="godot"
            if not a.collision_mesh
            and (a.route or a.suggest_route or a.spawn_route is not None)
            else "visual",
        )
        a = p.parse_args()
    if a.mode == "single-floor" and (a.invisible_walls or a.ignore_wall):
        p.error(
            "single-floor reconstructs visuals only. Select a static mode for wall options."
        )
    if a.invisible_walls is None and not a.ignore_wall and a.mode != "single-floor":
        a.invisible_walls = "ignore" if a.preset == "go2" else "keep"
    explicit_layer = a.layer is not None
    if not explicit_layer:
        a.layer = 1
    if a.hollow_csg and not a.repair_static:
        p.error("--hollow-csg requires --repair-static")
    if a.whole_grid_control and not a.repair_static:
        p.error("--whole-grid-control requires --repair-static")
    if a.repair_static and (
        a.mode != "surface"
        or a.roi
        or a.freeze_bodies
        or a.collision_mesh
        or a.frames
        or not a.align_front
    ):
        p.error(
            "Use --repair-static with an uncropped static front-aligned surface export"
        )
    if a.bake_size is not None and (
        not a.bake_materials or not 64 <= a.bake_size <= 4096
    ):
        p.error("--bake-size requires --bake-materials and a size between 64 and 4096")
    if a.bake_materials or a.static_visuals:
        a.visuals = True
    if a.project:
        if (
            not (a.project / "project.godot").is_file()
            or not (a.project / ".godot").is_dir()
        ):
            p.error("Import a trusted Godot project first. See README.md.")
        if (
            not a.scene
            or not a.scene.startswith("res://")
            or ".." in Path(a.scene[6:]).parts
            or not (a.project / a.scene[6:])
            .resolve()
            .is_relative_to(a.project.resolve())
            or not (a.project / a.scene[6:]).is_file()
        ):
            p.error("Provide --scene res://path/scene.tscn within this project")
    elif a.frames or a.scene or a.visuals or a.bake_csg:
        p.error("--frames, --scene, --bake-csg and --visuals need --project")
    if a.layer <= 0 or a.layer > 2**32 - 1 or a.frames < 0:
        p.error("Expected a positive layer mask and non-negative frame count")
    if a.target_area is not None or a.avoid_area:
        if not (a.route or a.suggest_route or a.spawn_route is not None):
            p.error("--target-area and --avoid-area require a route request")
        if (
            a.target_area == ""
            or a.robot_layer is not None
            and not 0 < a.robot_layer < 2**32
        ):
            p.error("Expected a nonempty target and a nonzero 32-bit robot layer")
    elif a.robot_layer is not None:
        p.error("--robot-layer requires --target-area or --avoid-area")
    if a.match_jolt_scales and (a.mode not in STATIC_MODES or a.frames):
        p.error("--match-jolt-scales needs a static collider export")
    if a.collision_mesh:
        if a.mode != "surface" or a.layer & (a.layer - 1):
            p.error(
                "--collision-mesh requires surface mode and a single collision layer"
            )
        if a.route_source == "godot":
            p.error(
                "Inferred mesh collision requires --route-source visual. Godot has no such source collider."
            )
    if a.support_depth_mm in ("auto", "local"):
        if a.mode != "surface" or not a.align_front or a.roi:
            p.error(
                f"--support-depth-mm {a.support_depth_mm} requires --mode surface --align-front without --roi"
            )
    elif a.support_depth_mm is not None and (
        a.mode != "surface"
        or not np.isfinite(a.support_depth_mm)
        or a.support_depth_mm <= 0
    ):
        p.error(
            "--support-depth-mm requires --mode surface and a positive finite depth"
        )
    if a.align_front and a.mode != "surface":
        p.error("--align-front needs --mode surface")
    if a.usd_mesh in USD_SOURCE_MODES and a.mode not in STATIC_MODES:
        p.error(f"--usd-mesh {a.usd_mesh} requires a static collision mode")
    if a.freeze_bodies and a.mode not in STATIC_MODES:
        p.error("--freeze-bodies requires a static collision mode")
    if a.visual_roi and not a.visuals:
        p.error("--visual-roi needs --visuals")
    if a.route_source == "godot" and (
        not a.project or not (a.route or a.suggest_route or a.spawn_route is not None)
    ):
        p.error("--route-source godot requires --project and a route request")
    if a.route and (not np.isfinite(a.route).all() or not 0 < a.route[4] <= 200):
        p.error("--route needs finite coordinates and a length in (0, 200] metres")
    if a.xy_bounds and not (a.mode == "single-floor" or a.suggest_route):
        p.error("--xy-bounds needs --suggest-route or --mode single-floor")
    if a.mode in ("primitive-repair", "single-floor") and (a.roi or a.layer != 1):
        p.error("Selected mode does not support changing layer or 3D ROI")
    for vals in (a.roi, a.visual_roi, a.xy_bounds):
        if vals:
            lo, hi = np.asarray(vals).reshape(2, -1)
            if not np.isfinite(vals).all() or np.any(lo >= hi):
                p.error("Invalid bounding box")
    roi = np.array(a.roi).reshape(2, 3) if a.roi else None
    out = a.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error("Use an empty output path to preserve prior evidence")
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    record = {
        "options": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
        },
        "status": "incomplete",
        "export_status": "pending",
        "route_status": "not_run"
        if a.route or a.suggest_route or a.spawn_route is not None
        else "not_requested",
    }
    write_json(out / "run.json", record)
    try:
        source = a.snapshot or out / "source"
        if a.project:
            with (out / "snapshot.log").open("w") as log:
                subprocess.run(
                    [
                        str(ROOT / "scripts/snapshot.sh"),
                        str(a.project.resolve()),
                        a.scene,
                        str(source),
                        str(a.frames),
                        "textures" if a.visuals else "",
                        ("repair" if a.repair_static else "csg") if a.bake_csg else "",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=300,
                )
            with (out / "snapshot.log").open(errors="replace") as log:
                record["godot_errors"] = sum("ERROR:" in line for line in log)
        snap = Snapshot(source)
        if a.repair_static:
            from .repair import static_layer

            decision = static_layer(
                snap,
                a.layer,
                explicit=explicit_layer,
                invisible_walls=a.invisible_walls,
            )
            record["layer_decision"] = decision
            a.layer = decision["effective"]
            record["options"]["layer"] = a.layer
        model = out / "model"
        record["source"] = {
            k: snap.doc.get(k) for k in ("engine", "source", "frames", "seed")
        }
        record["snapshot_sha256"] = {
            f: hashlib.sha256((source / f).read_bytes()).hexdigest()
            for f in ["scene.json", "buffers.bin"]
        }
        record["source_warnings"] = snap.doc.get("warnings", [])
        record["extraction_s"] = round(time.monotonic() - start, 3)
        areas = area_index(snap)
        write_json(model / "areas.json", areas)
        record["area_count"] = len(areas["areas"])
        collision_view = snap
        if a.match_jolt_scales:
            from .jolt import match_scales

            collision_view, adjustments = match_scales(snap)
            record["jolt_scale_adjustments"] = adjustments
        if a.collision_mesh:
            from .mesh_collision import add_mesh_collisions

            collision_view, inferred = add_mesh_collisions(
                collision_view, a.collision_mesh, a.layer
            )
            record["inferred_collision"] = inferred
        candidate = None
        if a.mode == "single-floor":
            from .support import recover

            candidate = recover(snap, model, xy_bounds=a.xy_bounds, usd_mesh=a.usd_mesh)
        else:
            if a.mode == "primitive-repair":
                gs, report = proposed(
                    snap, invisible_walls=a.invisible_walls, ignore_walls=a.ignore_wall
                )
            else:
                gs, report = convert(
                    collision_view,
                    roi,
                    a.layer,
                    a.mode,
                    support_depth_mm=a.support_depth_mm,
                    align_front=a.align_front,
                    freeze_bodies=a.freeze_bodies,
                    repair_static=a.repair_static,
                    whole_grid_control=a.whole_grid_control,
                    hollow_csg=a.hollow_csg,
                    invisible_walls=a.invisible_walls,
                    ignore_walls=a.ignore_wall,
                )
            record["wall_mode"] = report["invisible_walls"]["mode"]
            record["ignored_walls"] = [
                wall["path"] for wall in report["invisible_walls"]["ignored"]
            ]
            if not gs and snap.doc.get("visuals"):
                from .mesh_collision import mesh_choices

                choices = mesh_choices(snap)
                write_json(model / "mesh_candidates.json", choices)
                record["selectable_meshes"] = sum(
                    q["allowed"] for q in choices.values()
                )
            if a.match_jolt_scales:
                report["jolt_scale_adjustments"] = adjustments
            if a.collision_mesh:
                report["authored_shapes"] = len(snap.doc["colliders"])
                report["inferred_collision"] = inferred
            if (
                a.support_depth_mm == "local"
                and a.usd_mesh in USD_SOURCE_MODES
                and not (
                    report["issues"]
                    or report["mesh_warnings"]
                    or report["extraction_warnings"]
                )
            ):
                from collections import Counter

                from .backing import guard_box_seams
                from .convert import approximation_counts

                seam = guard_box_seams(gs, report["collision_decisions"])
                if seam["status"] != "no_matches":
                    report["box_seams"] = seam
                    record["box_seams"] = dict(
                        status=seam["status"], parts=len(seam["parts"])
                    )
                if seam["parts"]:
                    report["exported_types"] = dict(Counter(g["kind"] for g in gs))
                    report["approximations"] = approximation_counts(gs, a.mode)
            if a.repair_static:
                report["layer_decision"] = record["layer_decision"]
                record["recoveries"] = report.get("recoveries", [])
                record["path_captures"] = snap.doc.get("path_captures", [])
            export(
                gs, model, report, usd_mesh=a.usd_mesh, source_snapshot=collision_view
            )
        info = audit(model)
        write_json(model / "audit.json", info)
        if not info["serialization_ok"]:
            raise ValueError("Model audit failed. Inspect model/audit.json")
        record["model_shapes"] = info["n"]
        record["usd_shapes"] = info["usd"]
        record["export_status"] = "verified"
        notes = []
        if record.get("ignored_walls"):
            notes.append(
                f"Ignored {len(record['ignored_walls'])} wall(s). Check ground and obstacles "
                "beyond the original limits. See model/ignored_walls.json. "
                "To retain all game boundaries use --invisible-walls keep."
            )
        if a.repair_static and record["layer_decision"]["changed"]:
            notes.append(
                "Using the sole active static layer. Check its intended interaction with the robot."
            )
        if record.get("recoveries") or record.get("path_captures"):
            notes.append(
                "Recovered collision candidates require local checks. Inspect recoveries and path_captures."
            )
        if "box_seams" in record:
            if record["box_seams"]["parts"]:
                notes.append(
                    "Adjacent box proxies overlap below their common top. The horizontal edges use one float32 spacing of padding. Check contacts and boundary rays."
                )
            else:
                notes.append(
                    "Could not verify the internal seam treatment. The original box proxies were retained."
                )
        if record.get("jolt_scale_adjustments"):
            notes.append(
                "Jolt adjusts nonuniform primitive scales. Check jolt_scale_adjustments "
                "and the original Godot diagnostics retained with each native query."
            )
        if a.collision_mesh:
            notes.append(
                "Selected meshes have inferred collision. Check clearance, back faces and duplicates. "
                "Any visual route check reuses the selected art and is not independent source validation."
            )
        if a.freeze_bodies:
            record["frozen_shapes"] = report["frozen_shapes"]
            notes.append(
                "Selected moving bodies are static snapshots. Review frozen shapes and starting overlaps before testing."
            )
        if a.usd_mesh in USD_SOURCE_MODES:
            record["usd_source"] = report["usd_source"]
            if report["usd_source"].get("box_sources"):
                notes.append(
                    "USD kept verified box covers for selected solids. Check hits from inside and shared boundaries."
                )
            if report["usd_source"]["retained_proxies"]:
                notes.append(
                    "Some source meshes retain proxies. Inspect usd_source.retained_proxies in model/report.json."
                )
            if report["usd_source"]["meshes"]:
                notes.append(
                    "USD uses source faces for selected colliders. Check contacts separately in both engines."
                )
        if info["conversion_issues"]:
            notes.append("Some input shapes were skipped. Inspect model/report.json.")
        if a.mode != "single-floor" and report.get("approximations", {}).get(
            "thin_prism_4mm"
        ):
            notes.append(
                "Thin 4 mm panels are present. Verify dynamic contacts. For upward open sheets, compare --mode surface with --support-depth-mm."
            )
        if info["mesh_warning_count"]:
            notes.append(
                "Some hulls may close gaps. Inspect mesh_warnings in model/report.json."
            )
            if a.mode in ("components", "layered") and any(
                w["reason"] == "open_or_inconsistent" for w in report["mesh_warnings"]
            ):
                notes.append(
                    "Open components detected. Try --mode surface in a separate export and compare contacts."
                )
        if record.get("godot_errors"):
            notes.append(
                "Godot reported errors. Inspect snapshot.log before using the result."
            )
        if a.mode == "coacd":
            notes.append(
                "CoACD approximates concave surfaces. Check contacts and gaps."
            )
        if a.preset == "go2" and a.roi and a.support_depth_mm is None:
            notes.append(
                "Automatic backing is disabled for cropped scenes. Check supports and clearances outside the selected region."
            )
        if a.mode == "surface":
            methods = report["approximations"]
            if "auto_support" in report:
                info_auto = report["auto_support"]
                record["auto_support"] = {
                    k: info_auto[k] for k in ("considered", "applied", "counts")
                }
                if info_auto["counts"].get("partly_backed"):
                    notes.append(
                        "Some panels have been divided around possible lower surfaces. Check new seams and foot contacts."
                    )
                if info_auto["considered"] > info_auto["applied"]:
                    notes.append(
                        "Some panels retained their 4 mm backing to protect possible lower surfaces "
                        "or because coverage is uncertain. Inspect auto_support in model/report.json."
                    )
            if methods.get("front_prism_4mm"):
                notes.append(
                    "One-sided source faces have solid 4 mm proxies behind them. Check reverse contacts."
                )
            elif a.align_front and not methods.get("backed_surface"):
                notes.append(
                    "No open faces qualified for front alignment. Check snapshot side flags."
                )
            if methods.get("surface_prism_4mm"):
                notes.append(
                    "Open panels include 4 mm shells. Test seams and both sides."
                )
            if methods.get("backed_surface"):
                notes.append(
                    "Upward open panels extend below the surface. Check clearance underneath."
                )
            elif a.support_depth_mm is not None and a.support_depth_mm not in (
                "auto",
                "local",
            ):
                notes.append("No open panels qualified for the requested backing.")
        if record["source_warnings"]:
            notes.append("Review source warnings before treating coverage as complete.")
        if info["heightfields"]:
            notes.append(
                "Test foot contacts on heightfields, including internal cell edges."
            )
        if a.mode == "single-floor":
            notes.append(
                "Only the estimated support floor and local barriers were reconstructed."
            )
        if a.visuals:
            from .appearance import build

            visual_box = np.array(a.visual_roi).reshape(2, 3) if a.visual_roi else roi
            build(
                snap,
                a.project,
                model,
                visual_box,
                bake_size=(a.bake_size or 1024) if a.bake_materials else None,
                static_visuals=a.static_visuals,
                target_area=a.target_area,
            )
            visual = json.loads((model / "appearance.json").read_text())
            record["visuals"] = {
                "triangles": visual["triangles"],
                "mjcf_triangles": visual["mjcf_triangles"],
                "mjcf_cutouts": visual["mjcf_cutouts"],
                "omitted_visuals": len(visual["omitted_visuals"]),
                "albedo_textures": len(visual["textures"]),
                "shader_fallbacks": len(visual["shader_fallbacks"]),
                "missing_textures": len(visual["missing_textures"]),
            }
            if a.bake_materials:
                if visual["mjcf_cutout_fallbacks"]:
                    notes.append(
                        "Some MJCF opacity could not be represented. Inspect mjcf_cutout_fallbacks in model/appearance.json."
                    )
                bake = visual["bake"]
                record["visuals"]["bake"] = {
                    k: bake[k]
                    for k in ("attempted", "accepted", "failure")
                    if k in bake
                }
                if bake.get("failure"):
                    notes.append(
                        "Material baking failed. Original visual fallbacks remain. Inspect model/appearance.json."
                    )
                elif bake["accepted"]:
                    notes.append(
                        "Baked static material channels. Inspect shader and instance limitations in model/appearance.json."
                    )
            if visual["shader_fallbacks"] or visual["missing_textures"]:
                notes.append(
                    "Some visual materials use fallback colors. Inspect model/appearance.json."
                )
            if not visual["textures"]:
                notes.append(
                    "No supported albedo textures. Check custom shaders in Godot."
                )
        if a.route or a.suggest_route or a.spawn_route is not None:
            check_route(a, snap, out, roi, candidate, record, notes)
        record["notes"] = notes
        record["status"] = "review" if notes else "exported"
    except Exception as e:
        if record["export_status"] == "pending":
            record["export_status"] = "failed"
        record["status"] = "failed"
        record["error"] = str(e)
        raise
    finally:
        record["wall_s"] = round(time.monotonic() - start, 3)
        write_json(out / "run.json", record)
    print("GREC_RESULT", out, record["status"], *record.get("notes", []), sep="\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(f"grec: {error}") from None
