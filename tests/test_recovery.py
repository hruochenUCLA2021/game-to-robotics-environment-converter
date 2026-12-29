"""Recovery must fail closed on ambiguous layers, bad lattices and unsafe fills."""

import itertools
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
import trimesh
from grec.convert import convert, write_mjcf
from grec.repair import clearance_guard, lattice, shell, static_layer
from grec.terrain import heightfield, mesh
from grec.thin_grid import MAX_DEPTH, tiles


def item(mask, kind="StaticBody3D", disabled=False):
    return dict(body=kind, layer=mask, disabled=disabled)


@pytest.mark.parametrize(
    "bits,want",
    [([], 1), ([2], 2), ([2, 2], 2), ([2, 8], 1), ([6], 1), ([1, 8], 1), ([1 << 31], 1 << 31)],
)
def test_layer(bits, want):
    rows = [item(i) for i in bits] + [item(1, "Area3D"), item(4, "RigidBody3D"), item(1, disabled=True)]
    snap = SimpleNamespace(doc={"colliders": rows})
    assert static_layer(snap)["effective"] == want
    for request in (1, 2, 3, 4):
        assert static_layer(snap, request, explicit=True)["effective"] == request


def make_grid():
    x = np.linspace(-1.0, 1.0, 7)
    y = np.linspace(-0.5, 0.5, 5)
    z = np.array([[0.01 * i * j + 0.025 * j for i in range(7)] for j in range(5)])
    h = heightfield(x, y, z)
    v, f = mesh(h)
    return v[f[:, ::-1]].reshape(-1, 3) + h["pos"]


def test_jitter_and_mirroring():
    v = make_grid()
    v[np.isclose(v[:, 0], 0), 0] += 0.00005
    h, info = lattice(v, 1)
    assert info["peak_xy_drift_mm"] == pytest.approx(0.05)
    assert np.allclose(lattice(v.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3), -1)[0]["grid"], h["grid"])


@pytest.mark.parametrize(
    "problem",
    ("missing", "duplicate", "reverse", "jitter", "layers", "hole", "nonfinite", "different_diag"),
)
def test_reject_improper_grid(problem):
    v = make_grid()
    if problem == "missing":
        v = v[:-3]
    elif problem == "hole":
        v = v[:-6]
    elif problem == "duplicate":
        v[:3] = v[3:6]
    elif problem == "reverse":
        v[:3] = v[:3][::-1]
    elif problem == "jitter":
        v[0, 0] += 0.001
    elif problem == "layers":
        v[1, 2] += 0.01
    elif problem == "nonfinite":
        v[0, 0] = np.nan
    elif problem == "different_diag":
        a, c, b, d, _, _ = v[:6].copy()
        # Triangles LL,UR,LR and LL,UL,UR become LL,UL,LR and LR,UL,UR.
        d = v[4].copy()
        v[:6] = [a, d, b, b, d, c]
    with pytest.raises(ValueError):
        lattice(v, 1)


def test_cannot_assume_a_missing_lower_deck():
    c = item(1)
    p = dict(
        **item(1),
        transform=np.eye(3).tolist() + [[0.0, -0.2, 0.0]],
        kind="BoxShape3D",
        size=[0.5, 0.1, 0.5],
    )
    snap = SimpleNamespace(doc={"colliders": [c, p]})
    f = heightfield([-1, 1], [-1, 1], np.zeros((2, 2)))
    with pytest.raises(ValueError):
        clearance_guard(c, snap, 1, f)


@pytest.mark.parametrize(
    "gap,partcount", [(0.0, 1), (0.01, 1), (-0.01, 2), (0.03, 2), (0.3, 2), (-0.3, 2)]
)
def test_terrain_skin_exact_top_and_bounded_underside(gap, partcount):
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation

    f = heightfield([0.0, 1.0], [0.0, 1.0], np.array([[0.0, 0.125], [0.125, 0.25 + 2 * gap]]))
    gs, report = tiles(f)
    assert report["maximum_fill_m"] <= MAX_DEPTH
    assert len(gs) == partcount
    eq = []
    for g in gs:
        pts = g["vertices"] @ Rotation.from_quat(np.roll(g["quat"], -1)).as_matrix().T + g["pos"]
        shell = trimesh.Trimesh(pts, g["faces"], process=False)
        assert shell.is_volume
        eq.append(ConvexHull(pts).equations)
    for x, y in itertools.product(np.arange(0.05, 1.0, 0.1), repeat=2):
        target = 0.125 * (x + y) + 2 * gap * min(x, y)
        intervals = []
        for e in eq:
            z = e[:, 2]
            rest = e[:, 0] * x + e[:, 1] * y + e[:, 3]
            if np.any(rest[abs(z) < 1.0e-10] > 1.0e-9):
                continue
            lo = (-rest[z < -1.0e-10] / z[z < -1.0e-10]).max()
            hi = (-rest[z > 1.0e-10] / z[z > 1.0e-10]).min()
            if hi >= lo:
                intervals.append((lo, hi))
        assert len(intervals) > 0
        assert max(i[1] for i in intervals) == pytest.approx(target, abs=1.0e-9)
        assert 0.020 - 1.0e-9 <= target - min(i[0] for i in intervals) <= MAX_DEPTH + 1.0e-9


def test_flat_grid_takes_one_box():
    gs, report = tiles(heightfield([0, 1, 2], [0, 1, 2], np.zeros((3, 3))))
    assert report["flat_cells"] == 4 and len(gs) == 1 and gs[0]["kind"] == "box"


def test_thin_grid_compiles_and_hits_both_sides(tmp_path):
    z = np.array([[0.0, 0.1, 0.2], [0.1, 0.2, 0.27], [0.2, 0.33, 0.37]])
    gs, _ = tiles(heightfield([0, 1, 2], [0, 1, 2], z))
    for i, g in enumerate(gs):
        g.update(id="m" + str(i), friction=0.8)
    write_mjcf(gs, tmp_path / "surface.xml")
    m = mj.MjModel.from_xml_path(str(tmp_path / "surface.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    assert m.ngeom == len(gs)
    for i, j in itertools.product(range(2), repeat=2):
        for x, y in ((0.15, 0.65), (0.95, 0.25), (0.47, 0.45), (0.12, 0.31)):
            u, v = z[j, i + 1], z[j + 1, i]
            h = (
                (1 - max(x, y)) * z[j, i]
                + min(x, y) * z[j + 1, i + 1]
                + max(x - y, 0) * u
                + max(y - x, 0) * v
            )
            p = np.asarray([i + x, j + y, h])
            n = np.array([0.0, 0.0, 1.0])
            top = mj.mj_ray(m, d, p + n, -n, None, 1, -1, None)
            bottom = mj.mj_ray(m, d, p - n, n, None, 1, -1, None)
            assert top == pytest.approx(1.0, abs=1.0e-6)
            assert 0.96 - 1.0e-6 <= bottom <= 0.98 + 1.0e-6


def test_open_or_inverted_csg_cannot_be_silently_filled():
    t = trimesh.creation.box().triangles
    with pytest.raises(ValueError):
        shell(t.reshape(-1, 3), 1)
    with pytest.raises(ValueError):
        shell(t[:-1, ::-1].reshape(-1, 3), 1)
    pieces, info = shell(t[:, ::-1].reshape(-1, 3), 1)
    assert len(pieces) == 6 and info["method"] == "inward_shell"


@pytest.mark.parametrize(
    "flags",
    [
        dict(mode="hull"),
        dict(mode="surface", align_front=False),
        dict(mode="surface", align_front=True, freeze_bodies="both"),
    ],
)
def test_recovery_not_available_on_incompatible_selections(flags):
    with pytest.raises(ValueError):
        convert(None, repair_static=True, **flags)
