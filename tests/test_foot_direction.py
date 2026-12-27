"""Check force orientation for each geom order and per-foot streaks."""

from types import SimpleNamespace

import numpy as np
import pytest

from grec.contacts import Monitor, configure_feet
from grec.trials import contact_screen


def test_contact_check_never_counts_unmeasured_as_clean():
    def row(seed, down=0, opposed=0, peaks=0, status="reached"):
        return dict(
            seed=seed,
            status=status,
            diagnostic=dict(
                downward_steps=down, opposed_steps=opposed, steps_over_10BW=peaks
            ),
        )

    unknown = dict(seed=0, status="reached")
    unmeasured = contact_screen([unknown])
    assert (
        unmeasured["trials_with"] is None
        and unmeasured["reached_without_flags"] is None
    )
    r = contact_screen(
        [
            unknown,
            row(1),
            row(2, down=3),
            row(3, opposed=4, peaks=5),
            row(4, status="timeout"),
        ]
    )
    assert r["review_seeds"] == [2, 3] and r["reached_without_flags"] == 1
    assert r["measured"] == 4 and r["unmeasured"] == 1
    assert list(r["trials_with"].values()) == [1, 1, 1]


def test_optional_foot_settings_leave_geometry_and_other_contacts_alone():
    names = ["FL", "FR", "RL", "RR", "slab"]
    geoms = {
        name: SimpleNamespace(
            name=name,
            solref=np.array([0.02, 1.0]),
            solimp=np.array([0.015, 1.0, 0.022, 0.5, 2.0]),
        )
        for name in names
    }
    model = SimpleNamespace(geom=geoms.__getitem__)
    original = configure_feet(model, "default")
    assert original["geoms"]["FL"]["solref"] == [0.02, 1.0]
    with pytest.raises(ValueError, match="Unsupported"):
        configure_feet(model, "unknown")
    firm = configure_feet(model, "firm")
    assert all(
        g["solimp"] == [0.1, 0.99, 0.011, 0.5, 2.0] for g in firm["geoms"].values()
    )
    assert all(g["solref"] == [0.01, 1.0] for g in firm["geoms"].values())
    assert geoms["slab"].solref[0] == 0.02 and geoms["slab"].solimp[0] == 0.015
    assert original["geoms"]["FL"]["solref"] == [0.02, 1.0]


@pytest.mark.parametrize("foot_first", [False, True])
def test_foot_contact_direction_and_consecutive_steps(monkeypatch, foot_first):
    names = ["FL", "FR", "RL", "RR", "floor"]

    def geom(name):
        gid = names.index(name) if isinstance(name, str) else name
        return SimpleNamespace(id=gid, name=names[gid])

    def point(foot, z, force):
        normal = np.array([np.sqrt(1 - z * z), 0.0, z])
        if foot_first:
            order = (foot, 4)
            normal = -normal
        else:
            order = (4, foot)
        return SimpleNamespace(
            geom=order,
            frame=np.r_[normal, np.zeros(6)],
            dist=-0.003,
            pos=np.zeros(3),
            load=force,
        )

    def measure(m, d, j, f):
        f[:] = 0
        f[0] = d.contact[j].load

    monkeypatch.setattr("grec.contacts.mj.mj_contactForce", measure)
    model = SimpleNamespace(geom=geom, body_mass=np.array([12.0]))
    data = SimpleNamespace(time=0.0, geom_xpos=np.zeros((5, 3)))
    monitor = Monitor(SimpleNamespace(m=model, d=data))
    frames = [
        [point(1, 1, 32), point(0, -1, 2), point(2, -0.94, 33)],
        [point(0, -0.96, 15), point(0, -1, 19)],
        [point(0, -1, 18), point(1, -1, 20)],
        [point(1, -1, 21)],
        [],
        [point(1, -1, 22)],
    ]
    for step, contacts in enumerate(frames):
        data.contact = contacts
        data.time = (step + 1) * 0.005
        monitor.record()
    result = monitor.summary()
    assert result["downward_steps"] == 4
    assert result["longest_downward_same_foot_steps"] == 2
    assert result["peak_downward_normal_N"] == 22
    assert result["opposed_steps"] == 0
    first = result["first_downward"]
    assert first["geometry"] == "floor" and first["foot"] == "FL"
    assert first["step"] == 1 and first["step_end_s"] == pytest.approx(0.010)
    assert first["inward_normal"][2] == pytest.approx(-0.96)
    assert first["normal_N"] == 15
    monitor.reset()
    data.contact = [point(0, 1.0, 40)]
    monitor.record()
    assert monitor.summary()["first_downward"] is None
    assert monitor.summary()["downward_steps"] == 0


def test_seed_reproduces_a_specific_original_initial_state():
    from grec.trials import initial

    for seed in (1701, 1742, 1746, 1900):
        original = initial("flat", seed - 1701)
        rerun = initial("flat", 0, first_seed=seed)
        for a, b in zip(original, rerun, strict=True):
            np.testing.assert_array_equal(a, b)
