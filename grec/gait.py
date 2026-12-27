"""Separate locomotion evidence from arrival. Measurements refer to samples, not continuous time."""

import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
THRESHOLD_N = 2.0


def cruise(t):
    t = np.asarray(t, float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Expected an increasing sequence of timestamps")
    return (t >= 2.0) & (t < t[-1] - 0.35)


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def loads(t, forces):
    """Screen a cruising window for loss of support and near-continuous loading of one leg."""
    keep = cruise(t)
    if forces is None or keep.sum() < 50:
        return {
            "measured": False,
            "reason": "no_contact_channels" if forces is None else "short_window",
        }
    f = np.asarray(forces)
    if f.shape != (len(t), 4) or not np.isfinite(f).all():
        raise ValueError("Expected finite FL, FR, RL, RR loads")
    support = f[keep] > THRESHOLD_N
    code = support @ [8, 4, 2, 1]
    count = support.sum(axis=1)
    fractions = support.mean(axis=0)
    flight = count == 0
    full = count == 4
    reasons = []
    if flight.mean() > 0.12 and full.mean() > 0.10:
        reasons.append("repeated_all_off_and_all_on")
    if flight.mean() > 0.8:
        reasons.append("little_recorded_support")
    if fractions.max() > 0.93:
        reasons.append("check_for_drag_or_stationary_foot")
    if fractions.min() < 0.08:
        reasons.append("check_for_unloaded_leg")
    return dict(
        measured=True,
        samples=len(count),
        threshold_N=THRESHOLD_N,
        load_fraction=dict(zip(LEGS, fractions.tolist())),
        support_counts=np.bincount(count, minlength=5).tolist(),
        no_load_fraction=float(flight.mean()),
        all_loaded_fraction=float(full.mean()),
        diagonal_only_fraction=float(np.mean((code == 6) | (code == 9))),
        three_or_four_fraction=float(np.mean(count >= 3)),
        longest_no_load_samples=longest(flight),
        review=reasons,
    )
