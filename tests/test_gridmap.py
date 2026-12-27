"""Check assembled Godot tiles against the original running physics world."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from grec.anchor import collision_heights
from grec.audit import audit
from grec.convert import convert, export
from grec.scene import Snapshot, raycast, write_json

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixture"


def test_rotated_mesh_library_cells(tmp_path):
    source = tmp_path / "src"
    model = tmp_path / "model"
    subprocess.run(
        [ROOT / "scripts/snapshot.sh", FIXTURE, "res://grid.tscn", source],
        check=True,
        timeout=60,
    )
    # Independent world-space probes for a rotated parent, negative cells,
    # centre offsets, cell scale, a rotated tile and a 2-shape item.
    xy = [
        [0.925, 1.225],
        [3.775, 4.925],
        [-2.6375, 7],
        [-1.3625, 7],
        [1, 8.625],
        [-2, 7],
        [1.44, 1.225],
        [0.925, 1.775],
        [4.325, 4.925],
        [3.775, 5.44],
    ]
    start = np.column_stack([xy, np.full(len(xy), 6.0)])
    queries = [[p, [*p[:2], 0], 4] for p in start] + [[start[0], [*xy[0], 0], 1]]
    write_json(tmp_path / "q.json", queries)
    subprocess.run(
        [
            ROOT / "scripts/godot.sh",
            "--path",
            FIXTURE,
            "--script",
            ROOT / "grec/ray_probe.gd",
            "--",
            "res://grid.tscn",
            tmp_path / "q.json",
            tmp_path / "ref.json",
        ],
        check=True,
        timeout=60,
    )
    ref = json.loads((tmp_path / "ref.json").read_text())
    assert ref[-1][0] == -1
    actual = np.array([6 - r[0] if r[0] >= 0 else np.nan for r in ref[:-1]])
    expected = [2.3, 3.3, 2.45, 2.45, np.nan, np.nan, np.nan, 2.3, 3.3, np.nan]
    np.testing.assert_allclose(actual, expected, atol=2e-5, equal_nan=True)
    snap = Snapshot(source)
    assert not snap.doc["warnings"]
    assert len(snap.doc["visuals"]) == 3 and len(snap.doc["colliders"]) == 4
    assert len(snap.doc["meshes"]) == 1
    assert len({c["path"] for c in snap.doc["colliders"]}) == 4
    assert all(
        c["mask"] == 32 and c["original"] == "GridMap" for c in snap.doc["colliders"]
    )
    assert not convert(snap)[0]
    shapes, report = convert(snap, layer=4)
    assert len(shapes) == 4
    assert all(g["friction"] == pytest.approx(0.35) for g in shapes)
    export(shapes, model, report)
    assert audit(model)["serialization_ok"]
    np.testing.assert_allclose(
        collision_heights(model, start), actual, atol=2e-5, equal_nan=True
    )
    vis, _, _ = snap.visual_mesh()
    distance, _ = raycast(vis, start, [0.0, 0.0, -1.0])
    # The art-only tile remains visible. The barriers have no mesh.
    expected[2:5] = [np.nan, np.nan, 2.6]
    np.testing.assert_allclose(6 - distance, expected, atol=2e-5, equal_nan=True)
    subset, _ = convert(snap, roi=np.array([[0, 0, 1], [2, 2, 3]]), layer=4)
    assert len(subset) == 1 and subset[0]["path"].startswith("Stage/Tiles")
