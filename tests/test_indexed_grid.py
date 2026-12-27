"""Small XY noise, opposite diagonals, absent cells and partial triangles."""

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from grec.anchor import collision_heights
from grec.audit import audit
from grec.convert import bounds, export
from grec.terrain import heightfield, mesh, patch_tiles


def grid(*, reverse=False, holes=False, partial=False, noise=0.002):
    x = np.linspace(0.0, 4.0, 9)
    y = np.linspace(0.0, 1.5, 7)
    xx, yy = np.meshgrid(x, y)
    zz = 0.03 * np.sin(2.0 * xx) * np.cos(2.0 * yy)
    v = np.stack([xx, yy, zz], axis=-1)
    # Keep boundary medians identical to the analytic reference.
    v[1:-1, 1:-1, :2] += np.random.default_rng(1701).uniform(-noise, noise, (5, 7, 2))
    faces = []
    for i in range(6):
        for j in range(8):
            if holes and (i, j) == (3, 4):
                continue
            p = i * 9 + j
            pair = (
                [[p, p + 1, p + 9], [p + 1, p + 10, p + 9]]
                if reverse
                else [[p, p + 1, p + 10], [p, p + 10, p + 9]]
            )
            if partial and (i, j) == (1, 1):
                pair.pop()
            faces.extend(pair)
    return trimesh.Trimesh(v.reshape(-1, 3), faces, process=False)


def write_tiles(parts, folder):
    for i, g in enumerate(parts):
        g.update(id="tile" + str(i), path="Terrain", friction=0.65)
    export(parts, folder, {})
    assert audit(folder)["serialization_ok"]


@pytest.mark.parametrize("reverse", [False, True])
def test_grid_snap_diagonal_and_contact_queries(reverse, tmp_path):
    source = grid(reverse=reverse)
    pieces = patch_tiles(source)
    assert len(pieces) == 1
    g = pieces[0]
    assert g["source_triangles"] == 96 and g["max_xy_shift_mm"] < 3.0
    assert np.allclose(bounds(g)[:, :2], [[0.0, 0.0], [4.0, 1.5]])
    write_tiles(pieces, tmp_path)
    v, f = mesh(g)
    world = v @ Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix().T + g["pos"]
    source_tri = source.triangles.copy()
    source_tri[:, :, 0] = np.round(source_tri[:, :, 0] * 2) / 2.0
    source_tri[:, :, 1] = np.round(source_tri[:, :, 1] * 4) / 4.0

    # Compare each triangle, not just the vertices shared by both diagonals.
    def as_set(t):
        return {tuple(sorted(tuple(x) for x in np.round(row, 7))) for row in t}

    assert as_set(world[f]) == as_set(source_tri)
    centers = source_tri.mean(axis=1)
    hits = collision_heights(tmp_path, centers + [0.0, 0.0, 2.0])
    np.testing.assert_allclose(hits, centers[:, 2], atol=1e-6)


@pytest.mark.parametrize("reverse", [False, True])
def test_missing_cell_and_single_triangle_keep_void(reverse, tmp_path):
    src = grid(reverse=reverse, holes=True, partial=True)
    pieces = patch_tiles(src)
    assert sum(g["source_triangles"] for g in pieces) == len(src.faces)
    assert sum(g["kind"] == "mesh" for g in pieces) == 1
    write_tiles(pieces, tmp_path)
    points = np.array(
        [[2.25, 0.875, 2.0], [1.75, 0.875, 2.0], [0.58, 0.44, 2.0], [0.58, 0.28, 2.0]]
    )
    present = np.isfinite(collision_heights(tmp_path, points))
    assert present.tolist() == [False, True, reverse, True]


def test_large_warp_or_overlapping_cells_do_not_get_regridded():
    assert patch_tiles(grid(noise=0.08)) is None
    src = grid()
    bad = trimesh.Trimesh(
        src.vertices, np.vstack([src.faces, src.faces[0]]), process=False
    )
    with pytest.raises(ValueError, match="duplicate"):
        patch_tiles(bad)


def test_very_shallow_grid_uses_its_measured_height_range(tmp_path):
    g = heightfield([0, 1], [0, 1], np.array([[0.0, 0.00015], [0.0001, 0.0]]))
    write_tiles([g], tmp_path)
    assert g["size"][2] == pytest.approx(0.00015)
