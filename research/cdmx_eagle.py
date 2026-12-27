"""Experimental static-collider input for the WebGPU CDMX Eagle scene.

Read a per-line dump of ground.cover.query() from the pinned local build.
Coordinates are Y up. The parent map is compressed artistically. Treat one
scene unit as one simulated metre, never as a surveyed distance. No original
game executable, controller, characters, textures or map data are included.
"""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from grec.audit import audit
from grec.clearance import envelope
from grec.convert import export
from grec.scene import write_json
from grec.verification import model_digests

KINDS = {"wall", "quay", "pier", "rail", "trestle", "beam", "trunk", "post"}
FIELDS = ("x", "z", "w", "d", "lo", "hi", "s", "c")
# Authoring a six-figure number of siblings in one USD scope is expensive.
# A grouping threshold, not a cap on the input or a streaming boundary.
GROUP_AFTER = 4096
DEFAULT_TILE = 64.0


def reject(obj):
    if obj.get("craft") or obj.get("dx") or obj.get("dz"):
        return "moving"
    if obj["kind"] not in KINDS:
        return obj["kind"]
    if obj.get("leanX") or obj.get("leanZ") or obj.get("slopes"):
        return "sloping"
    if obj.get("round") and abs(obj["w"] - obj["d"]) > 1e-7:
        return "elliptical"
    return None


def records(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf8") as stream:
        for index, line in enumerate(stream):
            r = json.loads(line)
            if (
                not isinstance(r, dict)
                or not isinstance(r.get("kind"), str)
                or not isinstance(r.get("round"), bool)
            ):
                raise ValueError(f"Invalid cover record {index}")
            x, z, w, d, lo, hi, s, c = (float(r[k]) for k in FIELDS)
            if (
                not all(math.isfinite(v) for v in (x, z, w, d, lo, hi, s, c))
                or min(w, d, hi - lo) <= 0
                or abs(s * s + c * c - 1) > 1e-5
            ):
                raise ValueError(f"Invalid dimensions or orientation at {index}")
            r.update(zip(FIELDS, (x, z, w, d, lo, hi, s, c)))
            yield index, r


def extents(o):
    x, z, w, d, _, _, s, c = (o[k] for k in FIELDS)
    dx, dz = abs(c) * w + abs(s) * d, abs(s) * w + abs(c) * d
    return x - dx, z - dz, x + dx, z + dz


def intersects(bounds, area):
    return all(bounds[i + 2] >= area[i] and bounds[i] <= area[i + 2] for i in (0, 1))


def shape(index, o, origin):
    """The local axes in the source are (c,0,-s) and (s,0,c)."""
    x, z, w, d, lo, hi, s, c = (o[k] for k in FIELDS)
    if reject(o):
        raise ValueError("Only upright static boxes and circular posts can be exported")
    g = dict(
        id=f"c{index:06}",
        path=f"cdmx-eagle/cover/{o['kind']}/{index}",
        source="CDMX/" + o["kind"],
        external_source="cdmx_eagle",
        pos=[x - origin[0], origin[1] - z, (lo + hi) / 2],
        layer=1,
        friction=0.8,
        material_source="default",
    )
    if o["round"]:
        return dict(
            **g, kind="cylinder", quat=[1.0, 0.0, 0.0, 0.0], radius=w, height=hi - lo
        )
    half = math.atan2(s, c) * 0.5
    return dict(
        **g,
        kind="box",
        quat=[math.cos(half), 0.0, 0.0, math.sin(half)],
        size=[2 * w, 2 * d, hi - lo],
    )


def inside(o, x, z):
    dx = x - o["x"]
    dz = z - o["z"]
    if o["round"]:
        return dx**2 + dz**2 <= o["w"] ** 2
    return (np.abs(o["c"] * dx - o["s"] * dz) <= o["w"]) & (
        np.abs(o["s"] * dx + o["c"] * dz) <= o["d"]
    )


def support(cover, x, z, top):
    """Vertical first surface of accepted raw primitives, without game clearance padding."""
    h = np.full(len(x), -np.inf)
    for o in cover:
        if o["hi"] > top:
            continue
        ix = inside(o, x, z)
        h[ix] = np.maximum(h[ix], o["hi"])
    return h


def distances(model, pts):
    m = mj.MjModel.from_xml_path(str(model / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    ray = np.array([0.0, 0.0, -1.0])
    return np.array([mj.mj_ray(m, d, p, ray, None, 1, -1, None) for p in pts])


def check_route(model, route, origin, area, local, bodies):
    """Check converted geometry and raw collision input independently. Never synthesize water support."""
    a, b, floor, u, v = map(float, route)
    length = math.hypot(u - a, v - b)
    if not np.isfinite(route).all() or not 0 < length <= 200:
        raise ValueError("Route length must be in (0, 200] scene units")
    if any(
        min(a - area[0], area[2] - a, b - area[1], area[3] - b) < 0.65
        for a, b in ((a, b), (u, v))
    ):
        raise ValueError("Route is too close to the selected boundary")
    yaw = math.atan2(b - v, u - a)
    route = [a - origin[0], origin[1] - b, floor, math.degrees(yaw), length]
    s, j = np.meshgrid(
        np.linspace(-0.45, length + 0.45, math.ceil((length + 0.9) / 0.025) + 1),
        np.linspace(-0.36, 0.36, 19),
    )
    s = s.ravel()
    j = j.ravel()
    x = a + s * math.cos(yaw) - j * math.sin(yaw)
    z = b - s * math.sin(yaw) - j * math.cos(yaw)
    pts = np.column_stack((x - origin[0], origin[1] - z, np.full_like(s, floor + 0.6)))
    # Limit the vectorized checks to shapes whose projected extents
    # intersect the sample grid. Always keep the entire shape, including
    # an overhang whose centre lies outside the corridor.
    region = (x.min() - 1e-6, z.min() - 1e-6, x.max() + 1e-6, z.max() + 1e-6)
    local = [o for o in local if intersects(extents(o), region)]
    h = support([o for o in local if not reject(o)], x, z, floor + 0.6)
    source_bad = (~np.isfinite(h)) | (np.abs(h - floor) > 0.03)
    obs = Counter()
    for o in local:
        if o["hi"] <= floor + 0.045 or o["lo"] >= floor + 0.57:
            continue
        count = int(inside(o, x, z).sum())
        if count:
            obs[o["kind"]] += count

    def nearby(g):
        # Bounding circle in XY is conservative for arbitrarily rotated boxes.
        r = g["radius"] if g["kind"] == "cylinder" else math.hypot(*g["size"][:2]) / 2
        cx, cz = g["pos"][0] + origin[0], origin[1] - g["pos"][1]
        return intersects((cx - r, cz - r, cx + r, cz + r), region)

    blocked, obstacles = envelope(
        pts[:, 0],
        pts[:, 1],
        np.full_like(s, floor),
        [g for g in bodies if nearby(g)],
        low=0.045,
        high=0.57,
    )
    ranges = distances(model, pts)
    bad = (ranges < 0) | (np.abs(ranges - 0.6) > 0.03)
    mask = np.isfinite(h) & (ranges >= 0)
    delta = abs(pts[mask, 2] - h[mask] - ranges[mask])
    passed = not (
        bad.any() or source_bad.any() or blocked.any() or obs or np.any(delta > 0.0005)
    )
    report = dict(
        route=route,
        model_sha256=model_digests(model),
        eligible=passed,
        n=len(x),
        width_m=0.72,
        end_buffer_m=0.45,
        route_source="cdmx_eagle_ground_cover",
        raw_support_misses=int(source_bad.sum()),
        raw_obstacle_samples=dict(obs),
        blocked=int(blocked.sum()),
        obstacles=obstacles,
        mjcf_misses=int(bad.sum()),
        max_raw_mjcf_delta_mm=float(np.max(delta) * 1000) if len(delta) else None,
        scope="Flat corridor on static flight collision shapes, not art or moving agents. Orthogonal ray grid and body clearance. No water plane.",
    )
    write_json(model / "route_check.json", report)
    if passed:
        write_json(model / "route.json", route)
    return report


def fit_support(records, route, height):
    """Adjust the top of a single known deck after measuring its visible surface.

    Keep the existing footprint and bottom. Never create a slab, fill a gap
    or infer support from a visible prop. Reject ambiguous source ownership.
    """
    if route is None or not math.isfinite(height):
        raise ValueError("Measured surface height requires a finite checked route")
    x, z, h, u, v = map(float, route)
    if not all(map(math.isfinite, route)) or abs(height - h) > 0.03 + 1e-9:
        raise ValueError("Only a measured correction up to 30 mm is supported")
    span = math.hypot(u - x, v - z)
    if span <= 0:
        raise ValueError("Expected a nonzero route")
    axis = np.array([u - x, v - z]) / span
    normal = np.array([-axis[1], axis[0]])
    pts = np.stack(
        [
            np.array([x, z]) + axis * s + normal * k
            for s in (-0.45, span + 0.45)
            for k in (-0.36, 0.36)
        ]
    )
    candidates = [
        (index, o)
        for index, o in records
        if o["kind"] in {"wall", "pier", "quay"}
        and not reject(o)
        and not o["round"]
        and abs(o["hi"] - h) < 0.0005
        and height > o["lo"]
        and inside(o, pts[:, 0], pts[:, 1]).all()
    ]
    if len(candidates) != 1:
        raise ValueError(
            "Correction requires exactly one existing support box under the corridor"
        )
    index, o = candidates[0]
    change = dict(
        id=f"c{index:06}",
        original_top=o["hi"],
        measured_top=height,
        delta_mm=1000 * (height - o["hi"]),
        scope="One original box top. Entire footprint retained. Raw collision input remains unchanged.",
    )
    fitted = [(i, dict(r, hi=height) if i == index else r) for i, r in records]
    return fitted, [x, z, height, u, v], change


def build(path, model, bounds, route=None, surface_y=None, tile_size=None):
    if tile_size is not None and (not math.isfinite(tile_size) or tile_size <= 0):
        raise ValueError("Expected a positive, finite tile size")
    a, b, c, d = map(float, bounds)
    if not (np.isfinite(bounds).all() and a < c and b < d):
        raise ValueError("Expected finite xmin zmin xmax zmax with positive area")
    if model.exists():
        raise FileExistsError("Choose a new output directory")
    origin = ((a + c) * 0.5, (b + d) * 0.5)
    selected = []
    bodies = []
    source_records = []
    omitted = Counter()
    counts = Counter()
    total = 0
    for index, o in records(path):
        total += 1
        if not intersects(extents(o), bounds):
            continue
        source_records.append((index, o))
    if tile_size is None and len(source_records) > GROUP_AFTER:
        tile_size = DEFAULT_TILE
    adjustment = None
    if surface_y is not None:
        source_records, route, adjustment = fit_support(
            source_records, route, surface_y
        )
    for index, o in source_records:
        selected.append(o)
        why = reject(o)
        if why:
            omitted[why] += 1
            continue
        counts[o["kind"]] += 1
        body = shape(index, o, origin)
        if tile_size is not None:
            # Unique ownership by source centre. Keep crossing shapes whole.
            x, z = (math.floor(o[key] / tile_size) for key in ("x", "z"))
            body["usd_scope"] = f"Tile_{x}_{z}".replace("-", "n")
        bodies.append(body)
    if not bodies:
        raise ValueError("No static masonry, timber, beam or post selected")
    report = dict(
        source="nim442/cdmx-eagle",
        schema="grec.cdmx/1",
        source_shapes=total,
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bounds_xz=list(bounds),
        origin_xz=list(origin),
        map_coordinates="X=x-originX; Y=originZ-z; Z=y",
        scene_units_per_m=1.0,
        selected=len(selected),
        exported=len(bodies),
        support_adjustment=adjustment,
        usd_tile_size=tile_size,
        usd_scopes=len({b["usd_scope"] for b in bodies if "usd_scope" in b}),
        by_kind=dict(counts),
        omitted=dict(omitted),
        scope="Whole touching shapes retained. Fixed friction 0.8. No water floor. Static collision subset only. No moving people, boats, cloth, goods, foliage or roof profiles.",
    )
    print(
        "GREC_CITY_SELECTED",
        len(selected),
        "source,",
        len(bodies),
        "static,",
        report["usd_scopes"],
        "USD scopes",
        flush=True,
    )
    export(bodies, model, report)
    print(
        "GREC_CITY_RELOADED",
        report["mjcf_reloaded"],
        report["usd_reloaded"],
        "checking per-shape geometry",
        flush=True,
    )
    check = audit(model)
    write_json(model / "audit.json", check)
    if not check["serialization_ok"]:
        raise ValueError("Reload failed. See audit.json")
    print(
        "GREC_CITY",
        total,
        len(selected),
        len(bodies),
        check["max_checked_error_mm"],
        flush=True,
    )
    if route:
        result = check_route(model, route, origin, bounds, selected, bodies)
        if adjustment:
            result["support_adjustment"] = adjustment
            result["route_source"] = "cdmx_eagle_fitted_cover"
            result["max_fitted_mjcf_delta_mm"] = result.pop("max_raw_mjcf_delta_mm")
            result["fitted_support_misses"] = result.pop("raw_support_misses")
            result["fitted_obstacle_samples"] = result.pop("raw_obstacle_samples")
            result["scope"] = (
                "Flat corridor after explicit single-box top correction. No water plane, dynamic objects or visual collision inference."
            )
            write_json(model / "route_check.json", result)
        if not result["eligible"]:
            raise ValueError("Route failed. See route_check.json")
        print("GREC_ROUTE", result["route"], result["n"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cover", type=Path)
    p.add_argument(
        "--bounds",
        type=float,
        nargs=4,
        metavar=("XMIN", "ZMIN", "XMAX", "ZMAX"),
        required=True,
    )
    p.add_argument(
        "--route", type=float, nargs=5, metavar=("X", "Z", "HEIGHT", "END_X", "END_Z")
    )
    p.add_argument(
        "--surface-y",
        type=float,
        help="Measured game-space height. Opt-in correction of a single verified deck top (within 30 mm).",
    )
    p.add_argument(
        "--tile-size",
        type=float,
        help="Group USD shapes by centre. Defaults to 64 scene units for over 4,096 selected records. All groups stay loaded.",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    try:
        build(a.cover, a.out, a.bounds, a.route, a.surface_y, a.tile_size)
    except (KeyError, ValueError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
