"""Attribute visuals to Godot areas without inferring behaviour from names or scripts."""

from .convert import proxies
from .scene import pose


def area_shape(snapshot, index, c):
    """Keep the original reference. Only export analytic, unambiguous point tests."""
    out = {"index": index}
    for key in ("path", "kind", "layer", "mask", "disabled", "original"):
        if key in c:
            out[key] = c[key]
    if "transform" not in c:
        out["unsupported"] = "missing transform"
        return out
    basis, origin = pose(c)
    out.update(origin_m=origin.tolist(), godot_local_to_world=basis.tolist())
    if c["kind"] not in {
        "BoxShape3D",
        "SphereShape3D",
        "CapsuleShape3D",
        "CylinderShape3D",
    }:
        out["unsupported"] = "no analytic point query for this shape"
        return out
    try:
        (v,) = proxies(c, snapshot, "components")
        if v["kind"] not in ("box", "sphere", "capsule", "cylinder"):
            raise ValueError("no analytic point query for a sheared shape")
        out["volume"] = {
            k: x.tolist() if hasattr(x, "tolist") else x for k, x in v.items()
        }
    except ValueError as exc:
        out["unsupported"] = str(exc)
    return out


def ancestors(path):
    """Yield scene parents from the nearest node to the root, on path boundaries."""
    while path != ".":
        path = path.rpartition("/")[0] or "."
        yield path


def area_index(snapshot, *, volumes=True):
    """Map source nodes and collider indices. The original snapshot stays intact."""
    nodes = snapshot.doc.get("nodes", [])
    areas = {
        n["path"]: {
            key: n[key]
            for key in (
                "path",
                "script",
                "groups",
                "monitoring",
                "monitorable",
                "connections",
            )
            if key in n
        }
        for n in nodes
        if n["type"] == "Area3D"
    }
    for area in areas.values():
        area.update(shapes=[], visuals=[])
    active = set()
    mixed = set()
    for i, c in enumerate(snapshot.doc["colliders"]):
        owner = c["path"].rpartition("/")[0] or "."
        if c["body"] == "Area3D" and owner in areas:
            if volumes:
                areas[owner]["shapes"].append(area_shape(snapshot, i, c))
            if not c["disabled"]:
                active.add(owner)
        elif c["body"] != "Area3D" and not c["disabled"]:
            # A visible child can itself own a static shape or have a solid sibling.
            mixed.update(a for a in ancestors(c["path"]) if a in areas)
    for node in snapshot.doc["visuals"]:
        for a in ancestors(node["path"]):
            if a in areas:
                areas[a]["visuals"].append(node["path"])
                break
    for p, area in areas.items():
        area["role"] = (
            "mixed" if p in mixed else "trigger_only" if p in active else "unconfirmed"
        )
    return {
        "schema": "grec.areas/1",
        "areas": list(areas.values()),
        "scope": "Whole snapshot before ROI and layer selection. Observed wiring only. No scripts or rewards.",
        "coordinates": "Metres, Z up. Volume quaternions are wxyz. Capsule height excludes the ends.",
    }


def trigger_visuals(snapshot):
    """Paths to skip only for support queries. All authored solids remain in force."""
    return {
        path
        for a in area_index(snapshot, volumes=False)["areas"]
        if a["role"] == "trigger_only"
        for path in a["visuals"]
    }
