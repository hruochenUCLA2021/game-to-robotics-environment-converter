"""Optional Godot UV2 bake for static ShaderMaterial appearances.

Only the render pass consumes these buffers. A fresh Godot process may see a
different procedural scene, so verify the complete oriented triangle soup before
applying any texture. No renderer is required for normal capture or conversion.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .scene import write_json

ROOT = Path(__file__).resolve().parents[1]


def jobs_for(snap, bounds):
    jobs = []
    originals = []
    for node, part, _, _ in snap.visible(bounds):
        if part.get("material_type") != "ShaderMaterial":
            continue
        path = node["path"]
        job = dict(
            node=node.get("grid", path),
            surface=int(part["surface"]),
            shader=part.get("shader", ""),
        )
        if "grid" in node:
            job["item"] = int(node["item"])
        elif "#" in path and path.rpartition("#")[2].isdigit():
            job["node"] = path.rpartition("#")[0]
        jobs.append(job)
        originals.append((node, part))
    return jobs, originals


def render(project, folder):
    godot = os.environ.get(
        "GODOT_BIN", str(ROOT / ".tools/godot/Godot_v4.7-stable_linux.x86_64")
    )
    cmd = [
        godot,
        "--rendering-driver",
        "vulkan",
        "--rendering-method",
        "forward_plus",
        "--audio-driver",
        "Dummy",
        "--disable-vsync",
        "--resolution",
        "480x270",
        "--windowed",
        "--path",
        str(Path(project).resolve()),
        "--script",
        str(ROOT / "grec/bake.gd"),
        "--",
        str(folder / "jobs.json"),
    ]
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        if not shutil.which("xvfb-run"):
            raise ValueError("No display or xvfb-run available for the Vulkan bake")
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 640x480x24 -nolisten tcp", *cmd]
    with (folder / "godot.log").open("w") as log:
        subprocess.run(
            cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=600
        )
    if any(
        "ERROR:" in line
        for line in (folder / "godot.log").read_text(errors="replace").splitlines()
    ):
        raise ValueError("Godot reported a rendering error. Inspect bake/godot.log")


def oriented_faces(index):
    # Canonical cyclic rotation preserves orientation and duplicate triangles.
    offset = index.argmin(axis=1)
    rows = index[np.arange(len(index))[:, None], (np.arange(3) + offset[:, None]) % 3]
    return rows[np.lexsort(rows.T[::-1])]


def check_topology(snap, part, vertices, faces):
    original = snap.read(part["v"])
    old = (
        snap.read(part["f"], 3, "<i4")
        if "f" in part
        else np.arange(len(original)).reshape(-1, 3)
    )
    if len(old) != len(faces) or not len(old):
        raise ValueError("UV2 changed triangle count")
    if any(
        index.min() < 0 or index.max() >= len(v)
        for index, v in ((old, original), (faces, vertices))
    ):
        raise ValueError("UV2 index out of range")
    # The unwrap may split points at seams or reorder triangles. Positions
    # and winding must be identical to the captured float32 geometry.
    _, labels = np.unique(np.vstack([original, vertices]), axis=0, return_inverse=True)
    labels = labels.reshape(-1)
    before = oriented_faces(labels[old])
    after = oriented_faces(labels[len(original) + faces])
    if not np.array_equal(before, after):
        raise ValueError("UV2 geometry or winding differs from the snapshot")


def read_bake(folder, rec, limit):
    key = rec["key"]
    if not re.fullmatch("b[0-9]{5,}", key):
        raise ValueError("Invalid bake identifier")
    nv, nf = int(rec["nv"]), int(rec["nf"])
    data = (folder / (key + ".bin")).read_bytes()
    if min(nv, nf) <= 0 or len(data) != 20 * nv + 12 * nf:
        raise ValueError("Invalid UV2 buffers")
    v = np.frombuffer(data, "<f4", 3 * nv).reshape(-1, 3)
    f = np.frombuffer(data, "<i4", 3 * nf, 12 * nv).reshape(-1, 3)
    uv = np.frombuffer(data, "<f4", 2 * nv, 12 * (nv + nf)).reshape(-1, 2)
    if (
        not np.isfinite(v).all()
        or not np.isfinite(uv).all()
        or uv.min() < -1e-5
        or uv.max() > 1.00001
    ):
        raise ValueError("Invalid unwrapped positions or UV range")
    for channel in ("color", "orm"):
        with Image.open(folder / f"{key}_{channel}.png") as image:
            if (
                list(image.size) != rec["size"]
                or max(image.size) > limit
                or image.mode != "RGBA"
            ):
                raise ValueError("Unexpected baked channel size or format")
            if channel == "color" and not image.getchannel("A").getextrema()[1]:
                raise ValueError("Empty albedo coverage")
            image.load()
    if rec.get("emission") and not (folder / f"{key}_emission.exr").stat().st_size:
        raise ValueError("Missing emission buffer")
    return dict(vertices=v, faces=f, uv=uv, texture="baked://" + key)


def collect(snap, originals, folder, doc, limit):
    if doc["backend"] != "forward_plus" or doc["engine"] != snap.doc["engine"]:
        raise ValueError("Different Godot version or unsupported rendering method")
    if len(doc["records"]) != len(originals):
        raise ValueError("Incomplete bake records")
    overlays = {}
    cached = {}
    checked = set()
    records = {}
    fallback = []
    for (node, part), rec in zip(originals, doc["records"]):
        source = dict(
            node=node["path"], surface=part["surface"], shader=part.get("shader", "")
        )
        try:
            if rec.get("reason"):
                raise ValueError(rec["reason"])
            key = rec["key"]
            if key not in cached:
                cached[key] = read_bake(folder, rec, limit)
            obj = cached[key]
            identity = (node["mesh"], part["surface"], key)
            if identity not in checked:
                check_topology(snap, part, obj["vertices"], obj["faces"])
                checked.add(identity)
            overlays[(node["path"], part["surface"])] = obj
            entry = records.setdefault(
                obj["texture"], dict(rec, shader=source["shader"], instances=[])
            )
            entry["instances"].append([node["path"], part["surface"]])
        except (ValueError, OSError, KeyError, TypeError) as exc:
            fallback.append(dict(source, reason=str(exc)))
    return overlays, dict(
        backend=doc["backend"],
        unique_jobs=doc["unique_jobs"],
        materials=records,
        accepted=len(overlays),
        attempted=len(originals),
        fallbacks=fallback,
    )


def bake_materials(snap, project, out, bounds, limit=1024):
    """Return optional visual overlays and explicit diagnostics, never physics."""
    if not isinstance(limit, int) or not 64 <= limit <= 4096:
        raise ValueError("Bake size must be 64 to 4096 pixels")
    jobs, originals = jobs_for(snap, bounds)
    if not jobs:
        return {}, dict(
            accepted=0, attempted=0, materials={}, fallbacks=[], unique_jobs=0
        )
    folder = Path(out).resolve() / "bake"
    folder.mkdir(exist_ok=False, parents=True)
    write_json(
        folder / "jobs.json",
        dict(
            jobs=jobs,
            scene=snap.doc["source"],
            frames=snap.doc.get("frames", 0),
            size_limit=limit,
            baked_csg=snap.doc.get("baked_csg", False),
        ),
    )
    try:
        render(project, folder)
        doc = json.loads((folder / "result.json").read_text())
        overlays, report = collect(snap, originals, folder, doc, limit)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        overlays = {}
        msg = (
            str(exc)
            if isinstance(exc, ValueError)
            else f"{type(exc).__name__}. Inspect bake/godot.log"
        )
        report = dict(
            accepted=0,
            attempted=len(jobs),
            materials={},
            failure=msg,
            fallbacks=[
                dict(
                    node=n["path"],
                    surface=p["surface"],
                    shader=p.get("shader", ""),
                    reason=msg,
                )
                for n, p in originals
            ],
        )
    report.update(
        size_limit=limit,
        scope="Static local mesh color. USD also uses ORM and optional emission. No live shader logic, vertex motion, tangent-space normal reconstruction or dynamic lighting.",
    )
    return overlays, report
