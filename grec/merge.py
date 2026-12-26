"""Consolidate complete rectangular components of static coplanar boxes.

Preserve projection, physical height, friction and layer. Leave irregular regions, holes
and positive-area overlaps alone. The input files are never modified.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
import shapely
from scipy.spatial.transform import Rotation
from .scene import write_json
from .convert import bounds, box, export
from .audit import audit


def simplify(shapes):
    groups = defaultdict(list)
    result = []
    for g in shapes:
        if g["kind"] != "box":
            result.append(g)
            continue
        rot = Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
        basis = abs(rot)
        if np.max(abs(basis - np.round(basis))) > 1e-10:
            result.append(g)
            continue
        low, high = bounds(g)
        if np.min(high - low) < 1.0e-7:
            result.append(g)
            continue
        key = (
            round(float(low[2]), 9),
            round(float(high[2]), 9),
            int(g.get("layer", 1)),
            float(g["friction"]),
            g.get("material_source", "default"),
        )
        groups[key].append((g, np.round(np.r_[low[:2], high[:2]], 9)))
    history = []
    taken = {g["id"] for g in shapes}
    for (z0, z1, layer, mu, material), members in groups.items():
        if len(members) == 1:
            result.append(members[0][0])
            continue
        regions = shapely.box(*np.array([xy for _, xy in members]).T)
        footprint = shapely.union_all(regions)
        index = shapely.STRtree(regions)
        used = set()
        for region in shapely.get_parts(footprint):
            if (
                region.geom_type != "Polygon"
                or len(region.interiors) > 0
                or not region.equals(region.envelope)
            ):
                continue
            ids = sorted(map(int, index.query(region, predicate="covers")))
            if len(ids) < 2:
                continue
            # Do not silently change multiply occupied volumes.
            if abs(shapely.area(regions[ids]).sum() - region.area) > 1e-10:
                continue
            if used.intersection(ids):
                raise ValueError("ambiguous component")
            used.update(ids)
            original = [members[i][0] for i in ids]
            lo_x, lo_y, hi_x, hi_y = region.bounds
            g = box(
                [(lo_x + hi_x) / 2, (lo_y + hi_y) / 2, (z0 + z1) / 2],
                [hi_x - lo_x, hi_y - lo_y, z1 - z0],
            )
            name = f"joined_{len(history):06}"
            while name in taken:
                name += "_"
            taken.add(name)
            source = sorted({v["path"] for v in original})
            g.update(
                id=name,
                path=source[0] if len(source) == 1 else "merged/" + name,
                source="rectangular_union",
                source_paths=source,
                layer=layer,
                friction=mu,
                material_source=material,
                approximation="coplanar_box_union_1nm",
            )
            result.append(g)
            history.append(
                dict(
                    output=name,
                    inputs=[v["id"] for v in original],
                    paths=source,
                    xy_bounds=region.bounds,
                    z_range=[z0, z1],
                    area_m2=region.area,
                )
            )
        result.extend(g for i, (g, _) in enumerate(members) if i not in used)
    # Preserve the ordering of unaffected shapes for stable rollout comparisons.
    rank = {g["id"]: i for i, g in enumerate(shapes)}
    rank.update({h["output"]: min(rank[k] for k in h["inputs"]) for h in history})
    result.sort(key=lambda g: rank[g["id"]])
    return result, history


def merge_model(src, out):
    src = Path(src)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use an empty output path")
    if not audit(src)["serialization_ok"]:
        raise ValueError("input audit failed")
    gs = json.loads((src / "shapes.json").read_text())
    report = json.loads((src / "report.json").read_text())
    reduced, changes = simplify(gs)
    report.update(
        before_shapes=len(gs),
        merge_source=str(src),
        merge_history=changes,
        exported_shapes=len(reduced),
        exported_types=dict(Counter(g["kind"] for g in reduced)),
        approximations=dict(
            Counter(g["approximation"] for g in reduced if "approximation" in g)
        ),
    )
    export(reduced, out, report)
    check = audit(out)
    write_json(out / "audit.json", check)
    if not check["serialization_ok"]:
        raise ValueError("output audit failed")
    print("GREC_MERGE", len(gs), "->", len(reduced), "groups", len(changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src")
    parser.add_argument("out")
    a = parser.parse_args()
    merge_model(a.src, a.out)
