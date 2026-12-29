"""Lightweight checks usable in both the converter and the Isaac Python environment."""

import hashlib
import json
from pathlib import Path

USD_SOURCE_MODES = ("source", "auto")


def visual_digests(model):
    """Fingerprint runtime assets only. Baking logs and UV scratch data are not needed."""
    import xml.etree.ElementTree as ET

    model = Path(model).resolve()
    metadata = json.loads((model / "appearance.json").read_text())
    names = {"appearance.json", "visuals.usdc", "with_visuals.usda", "with_visuals.xml"}
    names.update(metadata["textures"].values())
    for row in metadata.get("bake", {}).get("materials", {}).values():
        names.update(row["files"].values())
    for element in ET.parse(model / "with_visuals.xml").iter():
        if element.get("file"):
            names.add(element.get("file"))
    hashes = {}
    for name in sorted(names):
        path = (model / name).resolve()
        if (
            Path(name).is_absolute()
            or not path.is_relative_to(model)
            or not path.is_file()
        ):
            raise ValueError(f"Missing or external visual asset {name}")
        with path.open("rb") as source:
            hashes[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return hashes


def model_digests(model):
    hashes = {}
    optional = ("usd_meshes.json", "ignored_walls.json")
    for name in ("scene.xml", "scene.usdc", "shapes.json", *optional):
        if name in optional and not (Path(model) / name).is_file():
            continue
        with (Path(model) / name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashes


def check_wall_manifest(model, report):
    name = "ignored_walls.json"
    path = Path(model) / name
    ignored = report.get("invisible_walls", {}).get("ignored", [])
    if (
        bool(ignored) != path.is_file()
        or bool(ignored) != (name in report["sha256"])
        or (ignored and json.loads(path.read_text()) != ignored)
    ):
        raise ValueError("Missing or inconsistent ignored_walls.json")


def verified_input(model, *, require_route=False, require_visuals=False):
    """Reject stale model or route files before starting a simulation."""
    model = Path(model)
    report = json.loads((model / "report.json").read_text())
    review = json.loads((model / "audit.json").read_text())
    if not review.get("serialization_ok"):
        raise ValueError("The exported model failed its reload check")
    hashes = model_digests(model)
    expected = report["sha256"]
    check_wall_manifest(model, report)
    if (report.get("usd_mesh") in USD_SOURCE_MODES) != (
        "usd_meshes.json" in hashes
    ) or ("usd_meshes.json" in expected and "usd_meshes.json" not in hashes):
        raise ValueError("Missing or unexpected usd_meshes.json")
    for name, digest in hashes.items():
        if name == "shapes.json" and name not in expected:
            continue  # Older model reports recorded only MJCF and USD.
        if expected.get(name) != digest:
            raise ValueError(f"{name} changed after export")
    if "model_sha256" in review and review["model_sha256"] != hashes:
        raise ValueError("Audit belongs to a different model")
    if require_visuals:
        art = json.loads((model / "appearance_audit.json").read_text())
        if (
            not art.get("serialization_ok")
            or art.get("model_sha256") != hashes
            or art.get("visual_sha256") != visual_digests(model)
        ):
            raise ValueError("Visual files changed or belong to a different model")
    if require_route:
        check = json.loads((model / "route_check.json").read_text())
        if not check.get("eligible"):
            raise ValueError("The route failed the geometry checks")
        if "area_task" in check:
            digest = hashlib.sha256((model / "areas.json").read_bytes()).hexdigest()
            if digest != check["area_task"].get("areas_sha256"):
                raise ValueError(
                    "Area definitions changed after the task route was checked"
                )
        route = json.loads((model / "route.json").read_text())
        if route != check.get("route"):
            raise ValueError("The selected route differs from the checked route")
        if "model_sha256" in check and hashes != check["model_sha256"]:
            raise ValueError("The route was checked on a different model")
    return hashes
