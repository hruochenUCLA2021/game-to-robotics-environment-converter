"""Small checks for contact event logic and tiled heightfields, with no game assets."""

import json
from types import SimpleNamespace
import numpy as np
import pytest
from grec.contacts import Monitor
from grec.scene import write_json
from grec.convert import export
from grec.audit import audit
from grec.terrain3d import Regions, build, verify


def test_neighbor_regions_share_samples_and_retain_holes(tmp_path):
    n = 6
    src = tmp_path / "source"
    src.mkdir()
    doc = []
    for row in [-1, 0]:
        y, x = np.meshgrid(np.arange(n) + row * n, np.arange(n), indexing="ij")
        h = (x * 0.08 + y * 0.01 + np.sin(x * y) * 0.04).astype("<f4")
        control = np.zeros_like(h)
        if not row:
            control.view("<u4")[2, 3] = 4
        base = f"block_{row}"
        np.stack((h, control)).tofile(src / (base + ".bin"))
        doc.append(dict(n=n, row=row, col=0, spacing=1.0, file=base))
    write_json(src / "regions.json", doc)
    r = Regions(src)
    assert r.extent() == (0, -6, 5, 5)
    gs, report = build(r, r.extent(), limit=3)
    assert report["holes"] == 1 and report["active_triangles"] == (2 * 5 * 11 - 6)
    out = tmp_path / "baked"
    export(gs, out, report)
    assert audit(out)["serialization_ok"]
    verify(r, r.extent(), out, count=260)
    data = json.loads((out / "check.json").read_text())
    assert data["expected_holes"] >= 2
    for key in ["mjcf", "usd_mesh"]:
        assert (
            data[key]["filled_holes"]
            == data[key]["missed"]
            == data[key]["above_cm"]
            == 0
        )
    with pytest.raises(ValueError):
        r.section([-1, 0, 6, 5])


def test_invalid_heightfield_regions_are_not_combined(tmp_path):
    write_json(
        tmp_path / "regions.json", [dict(n=8, spacing=1), dict(n=8, spacing=0.5)]
    )
    with pytest.raises(ValueError):
        Regions(tmp_path)


@pytest.mark.parametrize(
    "second_foot,force,expected", [(0, 101, 1), (1, 101, 0), (0, 50, 0)]
)
def test_only_same_foot_and_strong_opposition_flagged(
    monkeypatch, second_foot, force, expected
):
    kinds = ["FL", "FR", "RL", "RR", "left", "right"]

    def geom(name):
        i = kinds.index(name) if isinstance(name, str) else name
        return SimpleNamespace(id=i, name=kinds[i])

    def contact(a, b, n):
        return SimpleNamespace(
            geom=(a, b),
            frame=np.r_[n, [0, 0, 0, 0, 0, 0]],
            dist=-0.004,
            pos=np.zeros(3),
        )

    d = SimpleNamespace(
        time=1.0,
        geom_xpos=np.zeros((6, 3)),
        contact=[
            contact(4, 0, [1.0, 0.0, 0.0]),
            contact(4, 0, [0.0, 1.0, 0.0]),
            contact(5, second_foot, [-1.0, 0.0, 0.0]),
        ],
    )
    m = SimpleNamespace(geom=geom, body_mass=np.array([1.0]))

    def reader(m, d, index, f):
        f[0] = [101, 110, force][index]

    monkeypatch.setattr("grec.contacts.mj.mj_contactForce", reader)
    monitor = Monitor(SimpleNamespace(m=m, d=d))
    monitor.record()
    result = monitor.summary()
    assert result["opposed_steps"] == expected
    if expected:
        assert result["first_contact_pair"]["cosine"] == pytest.approx(-1.0)
        assert result["first_contact_pair"]["pair"][1]["geometry"] == "right"
    else:
        assert result["first_contact_pair"] is None


def test_disabled_contact_sampling_is_explicit(tmp_path):
    from grec.trials import run

    class Simulator:
        measure_contacts = False

        def reset(self, p, yaw):
            self.p = p.copy()

        def state(self):
            return (
                self.p,
                np.array([1.0, 0.0, 0.0, 0.0]),
                np.zeros(3),
                np.zeros(3),
                np.zeros(12),
                np.zeros(12),
            )

        def step(self, cmd):
            self.p[0] += 1

    results = run(Simulator(), "flat", 1, tmp_path, "test")
    assert results[0]["status"] == "reached" and results[0]["avg_support_N"] is None
    assert not json.loads((tmp_path / "summary.json").read_text())["contact_sampling"]
    assert len((tmp_path / "trial_00.csv").read_text().splitlines()[0].split(",")) == 26
