"""A passed reload or route must refer to the exact files supplied to the runner."""

import json
import sys

import numpy as np
import pytest

from grec.audit import audit
from grec.convert import box, export
from grec.scene import write_json
from grec.verification import model_digests, verified_input
from research.drop_probe import main, measure


@pytest.fixture()
def model(tmp_path):
    root = tmp_path / "model"
    g = dict(
        box([0, 0, -0.2], [8, 3, 0.4]), id="g0", path="Fixture/Floor", friction=0.6
    )
    export([g], root, {})
    write_json(root / "audit.json", audit(root))
    route = [-2, 0, 0, 0, 4]
    write_json(root / "route.json", route)
    write_json(
        root / "route_check.json",
        dict(eligible=True, route=route, model_sha256=model_digests(root)),
    )
    return root


@pytest.mark.parametrize("name", ["scene.xml", "scene.usdc", "shapes.json"])
def test_changed_geometry_blocks_simulation(model, name):
    assert verified_input(model, require_route=True) == model_digests(model)
    with (model / name).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="changed after export"):
        verified_input(model, require_route=True)


def test_other_route_or_other_scene_is_not_verified(model):
    check = json.loads((model / "route_check.json").read_text())
    write_json(model / "route.json", [-1, 0, 0, 0, 3])
    with pytest.raises(ValueError, match="differs"):
        verified_input(model, require_route=True)
    write_json(model / "route.json", check["route"])
    check["model_sha256"]["scene.usdc"] = "different"
    write_json(model / "route_check.json", check)
    with pytest.raises(ValueError, match="different model"):
        verified_input(model, require_route=True)
    assert verified_input(model) == model_digests(model)


def test_older_report_still_usable(model):
    for name in ("report.json", "audit.json", "route_check.json"):
        rec = json.loads((model / name).read_text())
        rec.pop("model_sha256", None)
        rec.get("sha256", {}).pop("shapes.json", None)
        write_json(model / name, rec)
    assert verified_input(model, require_route=True) == model_digests(model)


@pytest.mark.parametrize(
    "x,ref,status",
    [(0, None, "measured"), (0, 0, "passed"), (0, 0.15, "review"), (9, 0, "review")],
)
def test_probe_is_separate_from_route(model, x, ref, status, tmp_path, monkeypatch):
    for name in ["route_check.json", "route.json"]:
        (model / name).unlink()
    before = model_digests(model)
    out = tmp_path / "measurement"
    args = ["drop_probe", str(model), "--at", str(x), "0", "2", "--out", str(out)]
    if ref is not None:
        args += ["--expected-z", str(ref)]
    monkeypatch.setattr(sys, "argv", args)
    main()
    rec = json.loads((out / "summary.json").read_text())
    assert rec["status"] == status
    assert rec["model_sha256"] == before == model_digests(model)
    log = np.loadtxt(out / "trajectory.csv", delimiter=",", skiprows=1)
    assert log.shape == (1001, 4)
    assert log[100, -1] == pytest.approx(2 - 9.81 * 0.2**2 / 2, abs=0.003)
    if x == 0:
        assert abs(rec["final_bottom_m"]) < 0.001
        assert rec["vertical_span_last_200ms_mm"] < 0.001
    else:
        assert rec["final_bottom_m"] < -15 and rec["vertical_span_last_200ms_mm"] > 1000
    with pytest.raises(SystemExit):
        main()


def test_probe_needs_finite_samples():
    trace = np.zeros((1001, 3))
    trace[20, 2] = np.nan
    with pytest.raises(ValueError):
        measure(trace, [0, 0, 0], 0.1)


def test_ray_statistics_keep_empty_and_displaced_separate():
    from research.ray_check import compare

    a = [[x, ""] for x in [0.4, 0.8, 1.0, -1.0, -1.0]]
    b = [[x, ""] for x in [0.401, 0.82, -1.0, 1.0, -1.0]]
    stats = compare(a, b, 0.01)
    assert stats["both_hit"] == 2 and stats["both_miss"] == 1
    assert stats["extra_hits"] == stats["missing_hits"] == stats["displaced"] == 1
    assert stats["first_disagreements"] == [1, 2, 3]
    assert stats["max_abs_mm"] == pytest.approx(20)
    assert compare([[-1, ""]], [[-1, ""]], 0.01)["max_abs_mm"] is None
    with pytest.raises(ValueError):
        compare(a, b[:-1], 0.01)


def test_seeded_segments_and_invalid_rays():
    from research.ray_check import region_rays, segments

    endpoints = region_rays([-5, -2, -1, 5, 2, 3], 80, 123)
    assert np.array_equal(endpoints, region_rays([-5, -2, -1, 5, 2, 3], 80, 123))
    assert len(segments(endpoints)) == 80
    assert {line[-1] for line in segments(endpoints)} == {4.0, 10.0}
    with pytest.raises(ValueError):
        segments([[[1, 2, 3], [1, 2, 3]]])
    with pytest.raises(ValueError):
        segments([[[1, 2, 3], [1, 2, np.nan]]])
    with pytest.raises(ValueError):
        region_rays([2, 2, 3, 0, 4, 5], 50, 123)


def test_live_godot_comparison(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    from grec.__main__ import main as convert_main
    from research.ray_check import main as rays_main

    src = Path(__file__).resolve().parents[1] / "tests/fixture"
    out = tmp_path / "export"
    # Use a fresh snapshot so the model has a real source and layer bitmask.
    subprocess.run(
        [
            src.parents[1] / "scripts/snapshot.sh",
            src,
            "res://support.tscn",
            tmp_path / "source",
        ],
        check=True,
        timeout=45,
    )
    monkeypatch.setattr(
        sys, "argv", ["grec", "--snapshot", str(tmp_path / "source"), "--out", str(out)]
    )
    convert_main()
    for name, coordinates, expected in [
        ("mixed", [[0, 0], [2, 0], [5, 5]], "matched"),
        ("empty", [[10, 10], [15, 15]], "review"),
    ]:
        rays = [[[x, y, 5], [x, y, -1]] for x, y in coordinates]
        write_json(tmp_path / "probes.json", rays)
        dest = tmp_path / name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "rays",
                str(out / "model"),
                "--project",
                str(src),
                "--out",
                str(dest),
                "--queries",
                str(tmp_path / "probes.json"),
            ],
        )
        rays_main()
        result = json.loads((dest / "summary.json").read_text())
        assert result["status"] == expected
        assert result["comparisons"]["godot_to_mujoco"]["disagreements"] == 0
        # A non-blocking Area3D sits above the slab.
        if name == "mixed":
            assert json.loads((dest / "godot.json").read_text())[0][0] == pytest.approx(
                3.0
            )


def test_start_overlaps_are_reported_separately_not_deleted(model):
    from research.ray_check import classify_starts, compare, start_breakdown

    shapes = json.loads((model / "shapes.json").read_text())
    rays = [[[0, 0, -0.1], [0, 0, 2]], [[1, 0, 2], [1, 0, -1]], [[0, 0, 1], [0, 0, -1]]]
    starts = classify_starts(rays, shapes)
    assert starts.tolist() == [True, False, False]
    ref = [[-1, ""], [2.0, ""], [1.0, ""]]
    hits = [[0.1, ""], [1.9, ""], [1.0, ""]]
    details = start_breakdown(starts, {"test": (ref, hits)}, 0.01)["comparisons"][
        "test"
    ]
    assert details == dict(flagged_start_disagreements=1, other_start_disagreements=1)
    assert compare(ref, hits, 0.01)["disagreements"] == 2
