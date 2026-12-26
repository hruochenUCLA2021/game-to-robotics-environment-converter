"""Replace local sampling seams by one certified rectangular visual footprint, if supported.

Only a horizontal rectangle with no projected holes and a single covering base box is allowed.
The procedure is opt-in. The resulting model is verified on the same unmodified route.
"""

from pathlib import Path
import json
from collections import Counter
import numpy as np
from shapely import Polygon, union_all
from .convert import box, bounds, export
from .scene import Snapshot, write_json
from .audit import audit
from .route import check_flat
from scipy.spatial.transform import Rotation


def rectangular_cover(snap, paths, h):
    polys = {}
    used = set()
    for node, _, v, f in snap.visible():
        if node["path"] not in paths:
            continue
        tri = v[f]
        if tri[:, :, 2].max() > h + 0.003:
            raise ValueError("not only a floor tile")
        faces = tri[np.min(tri[:, :, 2], axis=1) >= h - 0.03]
        for coords in faces[:, :, :2]:
            poly = Polygon(coords)
            if poly.area > 1e-12:
                polys.setdefault(node["path"], []).append(poly)
                used.add(node["path"])
    if not polys or used != set(paths):
        raise ValueError("missing visual footprint")
    # 10 micrometre resolution covers rounding noise in imported transforms.
    tiles = [union_all(shapes) for shapes in polys.values()]
    if any(t.geom_type != "Polygon" or len(t.interiors) for t in tiles):
        raise ValueError("individual footprint contains gaps")
    region = union_all(tiles, grid_size=0.00001)
    if (
        region.geom_type != "Polygon"
        or len(region.interiors)
        or region.symmetric_difference(region.envelope).area > 1e-8
    ):
        raise ValueError("visual union is not one horizontal rectangle without holes")
    return np.array(region.bounds).reshape(2, 2)


def covering_box(shapes, extent, height):
    for g in shapes:
        if g["kind"] != "box":
            continue
        r = Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix()
        if not np.allclose(np.max(abs(r), axis=1), 1, atol=1e-7, rtol=0):
            continue
        low, high = bounds(g)
        if (
            abs(high[2] - height) < 0.003
            and np.all(low[:2] <= extent[0])
            and np.all(high[:2] >= extent[1])
        ):
            return g
    raise ValueError("no continuous base collision found")


def merge(source, model, anchor, out):
    s = Snapshot(source)
    model = Path(model)
    anchor = Path(anchor)
    out = Path(out)
    recorded = json.loads((anchor / "anchor.json").read_text())
    route = json.loads((anchor / "route.json").read_text())
    s.doc["visuals"] = [
        n for n in s.doc["visuals"] if not n["path"].startswith(recorded["actor"] + "/")
    ]
    h = recorded["visible_z"]
    z = recorded["collision_z"]
    if not 0.03 < h - z < 0.10:
        raise ValueError("not a shallow overlay")
    extent = rectangular_cover(s, recorded["visuals"], h)
    gs = json.loads((model / "shapes.json").read_text())
    rep = json.loads((model / "report.json").read_text())
    substrate = covering_box(gs, extent, z)
    g = box([*extent.mean(0), (h + z) / 2], [*(extent[1] - extent[0]), h - z])
    g.update(
        id="recovered_deck",
        path="spawn/visual_union",
        source="visual_tiles",
        friction=substrate["friction"],
        layer=substrate["layer"],
        material_source="inherited",
        approximation="rectangular_deck_10um_snap",
    )
    gs.append(g)
    rep.update(
        recovered_slab=dict(
            visuals=recorded["visuals"],
            underlying_static=substrate["path"],
            extent=extent,
            vertical_interval=[z, h],
            scope="top proxy; decorative grooves, seams, and physical material not reconstructed",
        ),
        exported_shapes=len(gs),
        exported_types=dict(Counter(v["kind"] for v in gs)),
        approximations=dict(
            Counter(v["approximation"] for v in gs if "approximation" in v)
        ),
    )
    export(gs, out, rep)
    info = audit(out)
    write_json(out / "audit.json", info)
    if not info["serialization_ok"]:
        raise ValueError("serialization failed")
    before = check_flat(s, model, route, out / "baseline")
    after = check_flat(s, out, route)
    print("GREC_SLAB", g["size"], before, after, flush=True)
    if not after["eligible"]:
        raise ValueError("route rejected")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "model", "anchor", "out"):
        p.add_argument(key)
    merge(**vars(p.parse_args()))
