"""Optional surface-preserving conversion of large concave shells.
Avoid filling rooms with the convex hull of a connected wall/ceiling mesh.
"""

import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np
from .scene import Snapshot, pose
from .convert import export, hull


def restore(src, env, out):
    snap = Snapshot(src)
    path = Path(env)
    gs = json.loads((path / "shapes.json").read_text())
    rep = json.loads((path / "report.json").read_text())
    edits = []
    for i, c in enumerate(snap.doc["colliders"]):
        if c["kind"] != "ConcavePolygonShape3D" or not any(
            g["path"] == c["path"] and g["source"] == "ConcavePolygonShape3D"
            for g in gs
        ):
            continue
        a, t = pose(c)
        v = snap.read(c["points"]) @ a.T + t
        if min(np.ptp(v, axis=0)) < 2.0 or len(v) > 6000:
            continue
        # Bounded budget and opt-in: same method for independent maps, no string matching.
        parts = []
        for j, tri in enumerate(v.reshape(-1, 3, 3)):
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if np.linalg.norm(n) < 1e-9:
                continue
            shift = n / np.linalg.norm(n) * 0.002
            g = hull(np.vstack([tri - shift, tri + shift]))
            g.update(
                id=f"shell_{i:05}_{j:05}",
                path=c["path"],
                source=c["kind"],
                layer=c["layer"],
                friction=c.get("friction", 0.8),
                material_source="override" if "friction" in c else "default",
                approximation="surface_prism_4mm",
            )
            parts.append(g)
        if not parts:
            continue
        before = len(gs)
        gs = [g for g in gs if g["path"] != c["path"]]
        edits.append(dict(path=c["path"], before=before - len(gs), after=len(parts)))
        gs.extend(parts)
    rep.update(
        shell_repair=edits,
        exported_shapes=len(gs),
        exported_types=dict(Counter(g["kind"] for g in gs)),
        approximations=dict(
            Counter(g["approximation"] for g in gs if "approximation" in g)
        ),
    )
    export(gs, out, rep)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("env")
    p.add_argument("out")
    args = p.parse_args()
    restore(args.src, args.env, args.out)
