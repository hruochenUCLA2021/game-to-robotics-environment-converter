"""Gait and receipt checks must run with no third-party robot files."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grec.gait import LEGS, cruise, loads, longest
from grec.go2 import torque
from grec.locomotion import DEFAULT_POLICY, LABELS, SymmetryPolicy, create_policy
from grec.trials import guidance
from research.gait_check import cycles, metrics


def test_no_implicit_legacy_fallback(tmp_path):
    assert DEFAULT_POLICY == "symmetry"
    assert LABELS[DEFAULT_POLICY] == "symmetry_v1_77k"
    (tmp_path / "flat_v5.npz").write_bytes(b"unused")
    with pytest.raises(ValueError, match="--download-symmetry"):
        create_policy(DEFAULT_POLICY, tmp_path)
    with pytest.raises(ValueError, match="Unknown"):
        create_policy("arbitrary", tmp_path)


def test_bad_cache_and_wrong_pt_fail_closed(tmp_path):
    np.savez(tmp_path / "symmetry_v1_77k.npz", fake=np.ones(2, dtype="f"))
    with pytest.raises(ValueError, match="Unexpected symmetry"):
        create_policy("symmetry", tmp_path)
    (tmp_path / "himloco.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="checkpoint"):
        create_policy("himloco", tmp_path)


def test_term_history_newest_offsets_and_permutation():
    a = SymmetryPolicy.__new__(SymmetryPolicy)
    a.first = True
    a.history = np.zeros((10, 45), dtype="f")
    a.q = np.arange(12) + 10
    a.order = np.arange(12).reshape(3, 4).T.ravel()
    w = np.array([4, 8, 12.0])
    g = np.array([0.0, 0.0, -1.0])
    q = a.q + np.arange(12) * 0.25
    for j in range(13):
        a.last = np.arange(12) + 100 + j
        cmd = np.array([float(j), 0.1, -0.3])
        obs = a.observe(w + j, g, cmd, q, np.arange(12) * 20.0 + j)
        assert obs.dtype == np.float32 and obs.shape == (450,)
        np.testing.assert_allclose(obs[27:30], (w + j) / 4)
        np.testing.assert_allclose(obs[:3], (w + max(0, j - 9)) / 4)
        np.testing.assert_allclose(obs[57:60], g)
        np.testing.assert_allclose(obs[87:90], cmd)
        np.testing.assert_allclose(
            obs[198:210], [0, 1, 2, 0.25, 1.25, 2.25, 0.5, 1.5, 2.5, 0.75, 1.75, 2.75]
        )
        np.testing.assert_allclose(obs[318:330], a.order + j * 0.05)
        np.testing.assert_allclose(obs[438:], a.last)


def test_neutral_start_and_legacy_control_law():
    v = np.zeros(3)
    np.testing.assert_allclose(guidance("symmetry", 0.78, 0, 0.0, 0.0, v), 0.0)
    np.testing.assert_allclose(
        guidance("eppl-v5", 0.78, 0, 0.1, 0.1, v), [0.78, -0.048, -0.172]
    )
    np.testing.assert_allclose(
        torque(np.ones(3), np.zeros(3), np.zeros(3), 20.0, 0.5), 20.0
    )
    np.testing.assert_allclose(
        torque(np.ones(3), np.zeros(3), np.zeros(3), 40.0, 1.0), 23.5
    )
    np.testing.assert_allclose(
        torque(np.ones(3), np.zeros(3), np.ones(3) * 30, 40.0, 1.0), 0.0
    )


def test_arrival_does_not_hide_synchronous_support_loss():
    t = np.arange(350) * 0.02
    f = np.tile((np.arange(len(t)) // 4 % 2)[:, None], (1, 4)) * 45.0
    result = loads(t, f)
    assert result["measured"] and result["longest_no_load_samples"] == 4
    assert "repeated_all_off_and_all_on" in result["review"]
    assert result["diagonal_only_fraction"] == 0
    assert 0.48 < result["no_load_fraction"] < 0.52
    assert longest([True, False, True, True, True]) == 3


def test_alternating_feet_and_missing_measurements():
    t = np.arange(350) * 0.02
    f = np.array([[0.0, 50.0, 50.0, 0.0], [50.0, 0.0, 0.0, 50.0]])[
        np.arange(len(t)) // 12 % 2
    ]
    d = loads(t, f)
    assert d["diagonal_only_fraction"] == 1 and not d["review"]
    assert sum(d["support_counts"]) == cruise(t).sum()
    f[:, 3] = 50.0
    assert "check_for_drag_or_stationary_foot" in loads(t, f)["review"]
    assert not loads(t, None)["measured"]
    assert not loads(t[:50], f[:50])["measured"]
    with pytest.raises(ValueError):
        loads(t, f[:20])
    with pytest.raises(ValueError):
        loads(t[::-1], f)


def test_rolling_foot_is_not_sliding():
    t = np.arange(400) * 0.02
    radius = 0.03
    x = np.zeros((len(t), 4, 3))
    x[:, :, 2] = radius
    x[:, :, 0] = (0.2 * t)[:, None]
    rot = Rotation.from_rotvec(np.outer(t, [0, 0.2 / radius, 0])).as_matrix()
    rot = np.repeat(rot[:, None], 4, axis=1)
    r = metrics(
        t,
        x,
        rot,
        np.full(4, radius),
        np.zeros(len(t)),
        np.full((len(t), 4), 40.0),
        np.full(len(t), 0.33),
    )
    assert "missing_10mm_lift" in r["review"]
    for name in LEGS:
        assert r["feet"][name]["mean_patch_speed_mps"] < 1e-10
    assert cycles([0.03, 0, 0.012, 0.008, 0.012, 0.004, 0.014]) == 2


def test_first_second_is_not_misclassified_as_cruising():
    t = np.arange(390) * 0.02
    f = np.tile([30.0, 0.0, 0.0, 30.0], (len(t), 1))
    f[t < 1.99] = 0
    d = loads(t, f)
    assert d["no_load_fraction"] == 0
    assert d["support_counts"][2] == cruise(t).sum()


def test_new_cache_is_hidden_until_reference_matches(tmp_path, monkeypatch):
    from research import prepare_policy as prepare

    path = tmp_path / prepare.FILES["symmetry"]

    def actor(name, folder):
        target = folder / prepare.FILES[name]
        assert target.is_file()
        return target

    monkeypatch.setattr(prepare, "create_policy", actor)

    def reject(*args):
        assert not path.exists()
        raise ValueError("ONNX mismatch")

    monkeypatch.setattr(prepare, "compare_onnx", reject)
    weights = dict(test=np.arange(3))
    with pytest.raises(ValueError, match="ONNX mismatch"):
        prepare.verify_and_install(tmp_path, "symmetry", b"", 450, weights)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(prepare, "compare_onnx", lambda *_: 0.0)
    prepare.verify_and_install(tmp_path, "symmetry", b"", 450, weights)
    with np.load(path) as obj:
        np.testing.assert_array_equal(obj["test"], weights["test"])
    with pytest.raises(ValueError, match="Unexpected Go2"):
        prepare.install_symmetry(tmp_path, b"incorrect")
