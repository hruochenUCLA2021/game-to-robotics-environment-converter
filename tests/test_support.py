"""A reflected, double-sided deck and a suspended object above its centre."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from grec.__main__ import main
from grec.audit import audit
from grec.convert import convert, export
from grec.route import check_flat
from grec.scene import Snapshot

ROOT = Path(__file__).resolve().parents[1]
LINE = [-3.0, 0.0, 2.0, 0.0, 6.0]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    folder = tmp_path_factory.mktemp("deck")
    subprocess.run(
        [
            str(ROOT / "scripts/snapshot.sh"),
            str(ROOT / "tests/fixture"),
            "res://support.tscn",
            str(folder),
        ],
        check=True,
        timeout=90,
    )
    return folder


def read(path):
    return json.loads(path.read_text())


def run(monkeypatch, source, dest, *args):
    monkeypatch.setattr(
        sys,
        "argv",
        ["grec", "--snapshot", str(source), "--out", str(dest), *map(str, args)],
    )
    main()
    return read(dest / "run.json")


def make_model(snap, dest):
    shapes, report = convert(snap)
    export(shapes, dest, report)
    return shapes


def test_direct_export_is_independent_of_route(monkeypatch, source, tmp_path):
    original, checked = tmp_path / "direct", tmp_path / "checked"
    info = run(monkeypatch, source, original)
    assert info["status"] == "exported" and info["route_status"] == "not_requested"
    assert (
        not (original / "proposal").exists()
        and not (original / "model/route.json").exists()
    )
    assert read(original / "model/areas.json")["areas"][0]["groups"] == ["waypoints"]
    verified = run(monkeypatch, source, checked, "--route", *LINE)
    assert verified["route_status"] == "eligible"
    for name in ("shapes.json", "scene.xml", "scene.usdc"):
        assert (original / "model" / name).read_bytes() == (
            checked / "model" / name
        ).read_bytes()


def test_trigger_support_reray_retains_raw_measurements(source, tmp_path):
    snap = Snapshot(source)
    copy = deepcopy(snap.doc)
    assert len(make_model(snap, tmp_path)) == 1
    result = check_flat(snap, tmp_path, LINE)
    assert result["eligible"] and not result["blocked"]
    assert result["visual"]["off_3cm"] > 0 and result["support_visual"]["off_3cm"] == 0
    assert result["trigger_hits"] == {"Beacon/Glyph": result["visual"]["off_3cm"]}
    samples = np.load(tmp_path / "samples.npz")
    assert samples["trigger_mask"].sum() == result["visual"]["off_3cm"]
    assert np.max(abs(samples["support_visual"])) < 0.0001
    assert np.max(samples["visual"]) > 0.4 and snap.doc == copy


@pytest.mark.parametrize(
    "kind", ["solid", "nested", "unknown", "disabled", "unrelated"]
)
def test_keep_solid_ambiguous_or_unattached_visual(source, tmp_path, kind):
    snap = Snapshot(source)
    marker = next(n for n in snap.doc["nodes"] if n["path"] == "Beacon")
    trigger = next(c for c in snap.doc["colliders"] if c["body"] == "Area3D")
    if kind == "solid":
        marker["type"] = trigger["body"] = "StaticBody3D"
    if kind == "nested":
        snap.doc["colliders"].append(
            dict(trigger, path="Beacon/Glyph/Block/Shape", body="StaticBody3D")
        )
        snap.doc["nodes"].append(
            dict(marker, path="Beacon/Glyph/Block", type="StaticBody3D")
        )
    if kind == "unknown":
        snap.doc["colliders"].remove(trigger)
    if kind == "disabled":
        trigger["disabled"] = True
    if kind == "unrelated":
        snap.doc["visuals"][-1]["path"] = "BeaconOther/Glyph"
    make_model(snap, tmp_path)
    result = check_flat(snap, tmp_path, LINE)
    assert not result["eligible"]
    assert not result["trigger_hits"]
    assert result["visual"]["off_3cm"] > 0
    assert bool(result["blocked"]) == (kind in ("solid", "nested"))
    assert not (tmp_path / "route.json").exists()


def test_trigger_cannot_fill_a_hole(source, tmp_path):
    snap = Snapshot(source)
    snap.doc["visuals"] = [
        v for v in snap.doc["visuals"] if v["path"].startswith("Beacon/")
    ]
    make_model(snap, tmp_path)
    result = check_flat(snap, tmp_path, LINE)
    assert not result["eligible"]
    assert result["support_visual"]["missing"] == result["n"]


@pytest.mark.parametrize("mode", ["components", "single-floor"])
def test_suggestion_prefers_deck_top(monkeypatch, source, tmp_path, mode):
    info = run(monkeypatch, source, tmp_path, "--mode", mode, "--suggest-route")
    assert info["route_status"] == "eligible"
    route = read(tmp_path / "model/route.json")
    assert route[2] == pytest.approx(2.0) and route[-1] >= 5.0
    check = read(tmp_path / "model/route_check.json")
    assert check["eligible"] and check["trigger_hits"]["Beacon/Glyph"] > 0
    assert not (tmp_path / "proposal/scene.xml").exists()


def test_floor_underside_rejected(monkeypatch, source, tmp_path):
    result = run(monkeypatch, source, tmp_path, "--route", -3, 0, 0, 0, 6)
    assert result["status"] == "review" and result["export_status"] == "verified"
    assert result["route_status"] == "rejected"
    assert not (tmp_path / "model/route.json").exists()
    assert read(tmp_path / "model/route_check.json")["blocked"] > 0


def test_excessive_search_preserves_export(monkeypatch, source, tmp_path):
    info = run(
        monkeypatch,
        source,
        tmp_path,
        "--suggest-route",
        "--xy-bounds",
        -200,
        -200,
        200,
        200,
    )
    assert info["status"] == "review" and info["export_status"] == "verified"
    assert info["route_status"] == "unavailable" and "--xy-bounds" in str(info["notes"])
    assert not (tmp_path / "model/route.json").exists()
    assert audit(tmp_path / "model")["serialization_ok"]


def test_missing_static_does_not_enable_runtime(monkeypatch, tmp_path):
    src = tmp_path / "empty"
    src.mkdir()
    (src / "scene.json").write_text(
        json.dumps(
            {
                "schema": "grec.scene/1",
                "source": "res://empty.tscn",
                "engine": "4",
                "nodes": [],
                "colliders": [],
                "warnings": [],
                "meshes": {},
                "visuals": [],
                "frames": 0,
            }
        )
    )
    (src / "buffers.bin").write_bytes(b"")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="No collision geometry"):
        run(monkeypatch, src, out, "--suggest-route")
    info = read(out / "run.json")
    assert info["export_status"] == "failed" and info["route_status"] == "not_run"
    assert "--frames" in info["error"] and not (out / "model/scene.usdc").exists()


def variant(source, folder, update):
    folder.mkdir()
    doc = read(source / "scene.json")
    update(doc)
    (folder / "scene.json").write_text(json.dumps(doc))
    (folder / "buffers.bin").write_bytes((source / "buffers.bin").read_bytes())
    return folder


@pytest.mark.parametrize(
    "count,path,status",
    [
        (0, None, "unavailable"),
        (2, None, "unavailable"),
        (1, None, "eligible"),
        (2, "Pilot0", "eligible"),
        (2, "Pilot", "unavailable"),
    ],
)
def test_spawn_is_explicit_and_never_guesses_between_actors(
    monkeypatch, source, tmp_path, count, path, status
):
    def actors(doc):
        for i in range(count):
            doc["nodes"].append(
                dict(
                    type="CharacterBody3D",
                    path=f"Pilot{i}",
                    transform=[[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 2.2, 0]],
                )
            )

    src = variant(source, tmp_path / "source", actors)
    dest = tmp_path / "scene"
    args = ["--spawn-route"] + ([path] if path else [])
    result = run(monkeypatch, src, dest, *args)
    assert result["route_status"] == status and result["export_status"] == "verified"
    if status == "eligible":
        a = read(dest / "proposal/anchor.json")
        assert result["spawn_actor"] == a["actor"] == "Pilot0"
        assert a["visible_z"] == pytest.approx(2.0) and a["added_boxes"] == 0
        assert read(dest / "model/route_check.json")["trigger_hits"]
    else:
        assert not (dest / "model/route.json").exists() and result["status"] == "review"


def test_multiple_levels_require_independent_support(monkeypatch, source, tmp_path):
    def levels(doc):
        # Large visual-only deck below a higher, physically supported storey.
        low = deepcopy(doc["visuals"][0])
        low["path"] = "Decoration"
        low["transform"][3][1] -= 4.0
        doc["visuals"].append(low)

    src = variant(source, tmp_path / "source", levels)
    dest = tmp_path / "checked"
    result = run(monkeypatch, src, dest, "--suggest-route")
    assert result["route_status"] == "eligible"
    attempts = read(dest / "proposal/report.json")["attempts"]
    assert [t["route"][2] for t in attempts] == pytest.approx([-2.0, 2.0])
    assert "mjcf_missing" in attempts[0]["reasons"] and not attempts[1]["reasons"]
    assert read(dest / "model/route.json")[2] == pytest.approx(2.0)


def test_recheck_rejects_stale_route(source, tmp_path):
    snap = Snapshot(source)
    make_model(snap, tmp_path)
    assert check_flat(snap, tmp_path, LINE)["eligible"]
    assert (tmp_path / "route.json").exists()
    assert not check_flat(snap, tmp_path, [-3, 0, 0, 0, 6])["eligible"]
    assert not (tmp_path / "route.json").exists()


def test_no_downward_fallback_for_a_ceiling():
    import trimesh

    from grec.support import RouteUnavailable, floor_height

    ceiling = trimesh.Trimesh(
        [[0, 0, 2], [0, 8, 2], [8, 0, 2]], [[0, 1, 2]], process=False
    )
    with pytest.raises(RouteUnavailable, match="upward"):
        floor_height(ceiling)


def test_selection_outside_roi_is_not_an_export_failure(monkeypatch, source, tmp_path):
    info = run(
        monkeypatch,
        source,
        tmp_path,
        "--roi",
        -4,
        -2,
        0,
        4,
        2,
        4,
        "--xy-bounds",
        10,
        10,
        20,
        20,
        "--suggest-route",
    )
    assert info["route_status"] == "unavailable" and info["export_status"] == "verified"
    assert not (tmp_path / "model/route.json").exists()


def test_snapshot_without_area_info_is_safe(source, tmp_path):
    snap = Snapshot(source)
    snap.doc["nodes"] = []
    make_model(snap, tmp_path)
    r = check_flat(snap, tmp_path, LINE)
    assert (
        not r["trigger_hits"]
        and not r["eligible"]
        and "support_visual_off_3cm" in r["reasons"]
    )


def test_index_and_point_trace(source, tmp_path):
    from grec.areas import area_index
    from grec.events import PointTask, replay
    from grec.scene import write_json

    index = area_index(Snapshot(source))
    a = index["areas"][0]
    assert a["role"] == "trigger_only"
    assert a["monitoring"] and a["monitorable"]
    assert a["shapes"][0]["volume"]["pos"] == pytest.approx([0, 0, 2.55])
    task = PointTask(index, "Beacon", first_entry_reward=2.5)
    assert task.step([0, 0, 2.33]) == dict(
        inside=True, event="initial_inside", reward=0
    )
    assert task.step([0, 0.43, 2.33])["event"] == "exit"
    assert task.step([0, 0.42, 2.33])["reward"] == 2.5
    assert task.step([0, 0, 2.33])["reward"] == 0
    assert task.step([0.18, 0, 2.33])["event"] == "exit"
    assert task.step([0, 0, 2.33])["reward"] == 0
    assert task.entries == 2 and task.total == 2.5
    task.reset()
    assert task.entries == 0 and task.total == 0
    trace = tmp_path / "trial.csv"
    trace.write_text("t,x,y,z\n0,-2,0,2.33\n0.02,0,0,2.33\n0.04,2,0,2.33\n")
    write_json(tmp_path / "areas.json", index)
    events = replay(tmp_path, trace, "Beacon")
    assert [e["event"] for e in events["events"]] == ["enter", "exit"]
    assert events["entries"] == 1 and events["total_reward"] == 0
    trace.write_text("t,x,y,z\n0,0,0,1\n0,0,0,1\n")
    with pytest.raises(ValueError, match="timestamps"):
        replay(tmp_path, trace, "Beacon")


@pytest.mark.parametrize("kind", ["SphereShape3D", "CylinderShape3D", "CapsuleShape3D"])
def test_analytic_areas_tilt_and_translation(source, kind):
    from grec.areas import area_index
    from grec.events import PointTask

    snap = Snapshot(source)
    c = next(c for c in snap.doc["colliders"] if c["body"] == "Area3D")
    c.update(
        kind=kind,
        radius=0.5,
        height=2.0,
        transform=[[0, 1, 0], [-1, 0, 0], [0, 0, 1], [2, 3, 4]],
    )
    task = PointTask(area_index(snap), "Beacon")
    assert task.step([2, -4, 3])["inside"]
    assert not task.step([2, -3.4, 3])["inside"]
    assert task.step([2.9, -4, 3])["inside"] == (kind != "SphereShape3D")
    assert task.step([2.9, -3.55, 3])["inside"] == (kind == "CylinderShape3D")
    assert not task.step([3.1, -4, 3])["inside"]


@pytest.mark.parametrize(
    "case", ["disabled", "unsupported", "monitoring", "mask", "unknown", "bad_reward"]
)
def test_tasks_require_explicit_monitored_region(source, case):
    from grec.areas import area_index
    from grec.events import PointTask

    snap = Snapshot(source)
    c = next(c for c in snap.doc["colliders"] if c["body"] == "Area3D")
    if case == "unsupported":
        snap.doc["colliders"].append(
            dict(c, kind="ConcavePolygonShape3D", path="Beacon/Unsupported")
        )
    if case == "disabled":
        c["disabled"] = True
    if case == "mask":
        c["mask"] = 4
    if case == "monitoring":
        next(n for n in snap.doc["nodes"] if n["path"] == "Beacon")["monitoring"] = (
            False
        )
    index = area_index(snap)
    if case == "mask":
        assert PointTask(index, "Beacon", robot_layer=4).step([0, 0, 2.34])["inside"]
    with pytest.raises(ValueError):
        PointTask(
            index,
            "Beacon" if case != "unknown" else "Bea",
            first_entry_reward=np.nan if case == "bad_reward" else 0,
        )


def test_rejected_check_preserves_unrelated_route(source, tmp_path):
    snap = Snapshot(source)
    make_model(snap, tmp_path)
    path = tmp_path / "route.json"
    path.write_text("[1,2,3,4,5]")
    assert not check_flat(snap, tmp_path, [-3, 0, 0, 0, 6])["eligible"]
    assert read(path) == [1, 2, 3, 4, 5]


def test_decisions_explain_static_filtering(source):
    snap = Snapshot(source)
    shapes, report = convert(snap)
    assert [row["status"] for row in report["collision_decisions"]] == [
        "exported",
        "Area3D",
    ]
    assert report["collision_decisions"][0]["ids"] == [shapes[0]["id"]]
    assert all(row["mask"] == 1 for row in report["collision_decisions"])
    assert [
        row["status"] for row in convert(snap, layer=4)[1]["collision_decisions"]
    ] == ["layer", "Area3D"]


def test_collision_merge_preserves_area_index_but_requires_a_fresh_route(
    source, tmp_path
):
    from grec.areas import area_index
    from grec.merge import merge_model
    from grec.scene import write_json

    snap = Snapshot(source)
    original = snap.doc["colliders"][0]
    left = deepcopy(original)
    left["size"][0] = 4.0
    left["transform"][3][0] = -2
    right = deepcopy(left)
    right["path"] = "Deck/Other"
    right["transform"][3][0] = 2
    snap.doc["colliders"][:1] = [left, right]
    src = tmp_path / "source"
    out = tmp_path / "merged"
    make_model(snap, src)
    write_json(src / "areas.json", area_index(snap))
    assert check_flat(snap, src, LINE)["eligible"]
    merge_model(src, out)
    assert (out / "areas.json").read_bytes() == (src / "areas.json").read_bytes()
    assert not (out / "route.json").exists()
    merged = read(out / "shapes.json")
    assert len(merged) == 1
    decisions = read(out / "report.json")["collision_decisions"]
    assert decisions[0]["ids"] == decisions[1]["ids"] == [merged[0]["id"]]
    assert decisions[0]["before_merge"] != decisions[1]["before_merge"]
    assert audit(out)["serialization_ok"]


def test_recheck_does_not_write_through_linked_route(source, tmp_path):
    snap = Snapshot(source)
    model = tmp_path / "model"
    make_model(snap, model)
    target = tmp_path / "external.json"
    target.write_text("[1,2,3,4,5]")
    (model / "route.json").symlink_to(target)
    with pytest.raises(FileExistsError):
        check_flat(snap, model, LINE)
    assert read(target) == [1, 2, 3, 4, 5]
