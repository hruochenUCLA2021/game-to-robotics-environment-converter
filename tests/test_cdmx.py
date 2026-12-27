"""Synthetic static input only. Do not redistribute city data."""

import gzip
import json
import math

import numpy as np
import pytest

from grec.verification import verified_input
from research.cdmx_eagle import (
    build,
    distances,
    fit_support,
    inside,
    records,
    reject,
    shape,
)


def wall(**kwargs):
    ref = dict(
        x=5.0,
        z=0.0,
        lo=-2.0,
        hi=1.6,
        w=4.0,
        d=6.0,
        s=0.0,
        c=1.0,
        kind="wall",
        round=False,
    )
    ref.update(kwargs)
    return ref


def cover(tmp_path, items):
    p = tmp_path / "source.jsonl.gz"
    with gzip.open(p, "wt") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")
    return p


def test_static_roundtrip_tiny_yaw_and_holes(tmp_path):
    s = 1.47e-5
    items = [
        wall(),
        wall(x=8.0, z=2.0, w=0.14, d=0.7, lo=1.6, hi=3.0, s=math.sin(s), c=math.cos(s)),
        wall(x=7.0, z=3.0, lo=1.6, hi=2.2, w=0.07, d=0.07, kind="post", round=True),
        wall(x=9.0, kind="cloth"),
        wall(kind="goods"),
        wall(kind="leaves"),
        wall(kind="wall", dx=0.02),
        wall(z=20.0),
    ]
    p = cover(tmp_path, items)
    out = tmp_path / "world"
    d = build(p, out, [-5, -7, 11, 7], [5, 4, 1.6, 5, -4])
    assert d["selected"] == 7 and d["exported"] == 3 and d["source_shapes"] == 8
    assert d["omitted"] == dict(cloth=1, goods=1, leaves=1, moving=1)
    verified_input(out, require_route=True)
    assert json.loads((out / "route.json").read_text()) == [2.0, -4.0, 1.6, 90.0, 8.0]
    np.testing.assert_allclose(
        distances(out, [[2.0, 0.0, 3.0], [4.0, -3.0, 3.0], [-3.0, 0.0, 3.0]]),
        [1.4, 0.8, -1.0],
    )
    with pytest.raises(FileExistsError):
        build(p, out, [-5, -7, 11, 7])


def test_real_gap_and_unmodelled_props_block_route_approval(tmp_path):
    p = cover(tmp_path, [wall(z=3.25, d=2.75), wall(z=-3.25, d=2.75)])
    out = tmp_path / "gap"
    with pytest.raises(ValueError, match="Route failed"):
        build(p, out, [-5, -7, 11, 7], [5, 4, 1.6, 5, -4])
    assert not (out / "route.json").exists()
    assert json.loads((out / "route_check.json").read_text())["raw_support_misses"] > 0
    p = cover(tmp_path, [wall(), wall(kind="goods", lo=1.65, hi=1.92, w=0.15, d=0.18)])
    with pytest.raises(ValueError, match="Route failed"):
        build(p, tmp_path / "obstruction", [-5, -7, 11, 7], [5, 4, 1.6, 5, -4])


def test_fitting_preserves_the_source_footprint_and_bottom(tmp_path):
    src = wall()
    route = [5, 4, 1.6, 5, -4]
    r, path, log = fit_support([(18, src)], route, 1.614)
    assert log["id"] == "c000018" and log["delta_mm"] == pytest.approx(14.0)
    assert src["hi"] == 1.6 and route[2] == 1.6
    assert path[2] == 1.614 and r[0][1] == dict(src, hi=1.614)
    for candidates in ([], [(5, src), (8, src)], [(12, wall(w=0.2))]):
        with pytest.raises(ValueError):
            fit_support(candidates, route, 1.614)
    with pytest.raises(ValueError):
        fit_support([(2, src)], route, 1.9)
    p = cover(tmp_path, [src])
    build(p, tmp_path / "corrected", [-5, -7, 11, 7], route, 1.614)
    verified_input(tmp_path / "corrected", require_route=True)
    assert json.loads((tmp_path / "corrected/route.json").read_text())[2] == 1.614


def test_rotated_shape_local_axes_and_circle():
    a = math.pi / 4
    w = wall(s=math.sin(a), c=math.cos(a), w=2.0, d=0.3)
    assert inside(w, 6.0, -1.0) and not inside(w, 6.0, 1.0)
    g = shape(11, w, [1.0, 3.0])
    np.testing.assert_allclose(g["quat"], [math.cos(0.5 * a), 0, 0, math.sin(0.5 * a)])
    assert reject(wall(round=True, kind="trunk")) == "elliptical"
    with pytest.raises(ValueError):
        shape(3, wall(kind="leaves"), [0.0, 0.0])


def test_malformed_records_fail_before_any_export(tmp_path):
    for bad in (wall(c=0.0), wall(d=-1.0), wall(hi=float("nan")), wall(round="false")):
        with pytest.raises(ValueError):
            list(records(cover(tmp_path, [bad])))


def test_grouped_world_has_one_owner_for_crossing_boxes(tmp_path):
    from pxr import Usd, UsdPhysics

    p = cover(tmp_path, [wall(x=-1.0, w=3.0), wall(x=8.0, w=3.0, z=-3.0)])
    out = tmp_path / "tiled"
    report = build(p, out, [-12, -8, 12, 8], tile_size=4)
    assert report["usd_scopes"] == 2 and report["usd_reloaded"] == 2
    verified_input(out)
    st = Usd.Stage.Open(str(out / "scene.usdc"))
    paths = [
        str(x.GetPath()) for x in st.Traverse() if x.HasAPI(UsdPhysics.CollisionAPI)
    ]
    assert sorted(paths) == [
        "/World/Static/Tile_2_n1/c000001",
        "/World/Static/Tile_n1_0/c000000",
    ]
    np.testing.assert_allclose(
        distances(out, [[1.0, 0.0, 3.0], [3.5, 0.0, 3.0]]), [1.4, -1.0]
    )
    with pytest.raises(ValueError):
        build(p, tmp_path / "invalid", [-12, -8, 12, 8], tile_size=0)


def test_automatic_grouping_and_corridor_culling(tmp_path, monkeypatch):
    from research import cdmx_eagle as city

    monkeypatch.setattr(city, "GROUP_AFTER", 2)
    stuff = [wall(), wall(x=-220, z=-90), wall(x=177, z=140)]
    arena = [-260, -235, 260, 235]
    route = [5, 4, 1.6, 5, -4]
    out = tmp_path / "auto"
    report = build(cover(tmp_path, stuff), out, arena, route)
    assert report["usd_scopes"] == 3 and report["usd_tile_size"] == 64
    assert verified_input(out, require_route=True)
    # A long, low beam crosses the path, even with its centre in another tile.
    stuff.append(wall(kind="beam", x=110, z=3, w=105.2, d=0.25, lo=1.75, hi=1.98))
    with pytest.raises(ValueError, match="Route failed"):
        build(cover(tmp_path, stuff), tmp_path / "cross", arena, route)
    err = json.loads((tmp_path / "cross/route_check.json").read_text())
    assert err["raw_obstacle_samples"]["beam"] and err["obstacles"]["c000003"]
