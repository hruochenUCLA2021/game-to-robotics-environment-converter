"""Look for a supported, straight route that actually passes the original player spawn.

Opt-in floor correction adds boxes only on a connected, horizontal visual sheet above an
unbroken, lower physical floor. It never fills areas with missing support.
"""

import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco as mj
from scipy.ndimage import distance_transform_edt, label, map_coordinates
from .audit import audit
from .convert import box, export
from .scene import Snapshot, pose, raycast, write_json
from .clearance import envelope
from .support import rectangles
from .route import check_flat


def through_spawn(mask, step, center, limit=16.0, margin=0.6):
    """Longest straight segment through the center cell, clipped equally at both ends."""
    clear = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * step
    if clear[center, center] < margin:
        raise ValueError("No spawn clearance for this robot")
    t = np.arange(-center, center + 1)
    candidates = []
    for deg in range(0, 180, 3):
        r = np.deg2rad(deg)
        line = map_coordinates(
            clear, [center + t * np.sin(r), center + t * np.cos(r)], order=1
        )
        bad = np.flatnonzero(line < margin)
        i = bad[bad < center].max(initial=-1) + 1
        j = bad[bad > center].min(initial=len(t)) - 1
        n = min(j - i, round(limit / step))
        if n * step < 3:
            continue
        a = max(i, min(center - n // 2, j - n))
        candidates.append(
            (
                float(n * step),
                float(np.mean(line[a : a + n + 1])),
                deg,
                float(t[a] * step),
            )
        )
    if not candidates:
        raise ValueError("No eligible segment through the spawn")
    length, quality, deg, t0 = max(candidates)
    return length, deg, t0, clear


def collision_heights(path, starts):
    m = mj.MjModel.from_xml_path(str(path / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    ids = np.empty(1, np.int32)
    v = np.array([0.0, 0.0, -1.0])
    dist = np.array([mj.mj_ray(m, d, p, v, None, 1, -1, ids) for p in starts])
    return np.where(dist < 0, np.nan, starts[:, 2] - dist)


def plan(source, model, out, repair=False, *, radius=10.0, step=0.05):
    if not 1.0 <= radius <= 30.0 or not 0.02 <= step <= 0.2:
        raise ValueError("Invalid region")
    out = Path(out)
    model = Path(model)
    out.mkdir(parents=True, exist_ok=True)
    s = Snapshot(source)
    actors = [n for n in s.doc["nodes"] if n["type"] == "CharacterBody3D"]
    if len(actors) != 1:
        raise ValueError("Requires exactly one unambiguous character in this version")
    actor = actors[0]
    origin = pose(actor)[1]
    # The source CharacterBody disappears when the robot replaces it.
    s.doc["visuals"] = [
        n for n in s.doc["visuals"] if not n["path"].startswith(actor["path"] + "/")
    ]
    mesh, ends, names = s.visual_mesh(
        (origin - [radius + 1, radius + 1, 5], origin + [radius + 1, radius + 1, 1.0])
    )
    seed = origin + [0.0, 0.0, 0.35]
    dist, hit = raycast(mesh, seed[None, :], [0.0, 0.0, -1.0])
    h = float(seed[2] - dist[0])
    if not np.isfinite(h) or abs(h - origin[2]) > 4:
        raise ValueError("No visible support below spawn")
    count = int(round(radius / step))
    t = np.arange(-count, count + 1) * step
    X, Y = np.meshgrid(origin[0] + t, origin[1] + t)
    starts = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, h + 0.60)))
    vi, face = raycast(mesh, starts, [0.0, 0.0, -1.0])
    visual = (starts[:, 2] - vi).reshape(X.shape)
    phys = collision_heights(model, starts).reshape(X.shape)
    delta = h - phys[count, count]
    if not np.isfinite(delta):
        raise ValueError("No physical support at spawn")
    geometry = json.loads((model / "shapes.json").read_text())
    report = json.loads((model / "report.json").read_text())
    blocked, _ = envelope(X, Y, np.full(X.shape, h), geometry)
    # Permit recessed grooves within the predeclared 30 mm visual tolerance.
    # Keep the physical substrate tight and require visible cover above that plane.
    cover = (visual <= h + 0.003) & (visual >= h - 0.03) & (visual > phys + 0.001)
    change = cover & (abs(phys - (h - delta)) < 0.003) & ~blocked
    connected, _ = label(change)
    patch = (connected == connected[count, count]) & change
    info = dict(
        actor=actor["path"],
        anchor=origin,
        visible_z=h,
        collision_z=float(phys[count, count]),
        offset_mm=float(delta * 1000),
        radius=radius,
        step=step,
        root_visual=names[np.searchsorted(ends, hit[0], side="right")],
        patch_cells=int(patch.sum()),
        repair_requested=repair,
        added_boxes=0,
        checked_cell_area_m2=float(X.size * step**2),
    )
    write_json(out / "anchor.json", info)
    valid = ~blocked & (abs(visual - h) < 0.03)
    model_for_check = model
    if abs(delta) > 0.03:
        if not repair:
            raise ValueError(
                "Visual and physical support differ by more than 3 cm at spawn"
            )
        if not 0.03 < delta < 0.10 or patch.sum() * step**2 < 1.0:
            raise ValueError("Outside conservative upward repair envelope")
        info["max_overlay_deviation_mm"] = float(np.max(abs(visual[patch] - h)) * 1000)
        info["visuals"] = sorted(
            {
                names[i]
                for i in np.unique(
                    np.searchsorted(ends, face[patch.ravel()], side="right")
                )
            }
        )
        info["patch_assumption"] = (
            "Cell-centre mask for horizontal overlay. 0.8 default friction; inspect edges and holes."
        )
        for a, b, i, j in rectangles(patch):
            xy = [
                X[0, a] + (b - a - 1) * step / 2,
                Y[i, 0] + (j - i - 1) * step / 2,
                h - delta / 2,
            ]
            g = box(xy, [(b - a) * step, (j - i) * step, delta])
            g.update(
                path="spawn/visual_sheet",
                id=f"raised_{len(geometry)}",
                source="visual_union",
                friction=0.8,
                material_source="default",
                approximation="height_offset_overlay",
            )
            geometry.append(g)
            info["added_boxes"] += 1
        report.update(
            spawn_repair=info,
            exported_shapes=len(geometry),
            exported_types=dict(Counter(g["kind"] for g in geometry)),
            approximations=dict(
                Counter(g["approximation"] for g in geometry if "approximation" in g)
            ),
        )
        model_for_check = out / "adjusted"
        export(geometry, model_for_check, report)
        checked = audit(model_for_check)
        write_json(model_for_check / "audit.json", checked)
        if not checked["serialization_ok"]:
            raise ValueError("Overlay audit failed")
        valid &= patch
    else:
        valid &= abs(phys - h) < 0.025
    length, deg, t0, clear = through_spawn(valid, step, count)
    x, y = origin[:2] + t0 * np.array(
        [np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))]
    )
    route = [float(x), float(y), h, float(deg), length]
    info.update(
        candidate=route,
        anchor_distance_m=-t0,
        spawn_clearance_m=float(clear[count, count]),
    )
    write_json(out / "anchor.json", info)
    np.savez_compressed(
        out / "support.npz",
        x=X[0],
        y=Y[:, 0],
        visual=visual,
        original_physics=phys,
        valid=valid,
        blocked=blocked,
        clear=clear,
        overlay=patch if info["added_boxes"] else np.zeros_like(valid),
    )
    check = check_flat(s, model_for_check, route, out)
    print("GREC_ANCHOR", info["actor"], info["offset_mm"], route, check["eligible"])
    if not check["eligible"]:
        raise ValueError("Independent route check failed")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    plan(args.source, args.model, args.out, args.repair)
