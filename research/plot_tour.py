"""Draw the measured Go2 path over the converter's single-floor occupancy grid."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon

from research.sponza_tour import RECORDING


def draw(model, out):
    with np.load(model / "support.npz", allow_pickle=False) as f:
        x, y = f["x"], f["y"]
        ground, wall = f["ground"], f["blocked"]
    with np.load(RECORDING, allow_pickle=False) as f:
        track = f["trace"]
    xy = track[:, 1:3]
    dist = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    bg, ink, gray = "#0D1924", "#F2F7FA", "#A0B7C9"
    colors = ["#FFD37C", "#6DE1C7", "#7ABBFF", "#FF8E85"]
    fig = plt.figure(figsize=(12, 6.88), facecolor=bg, dpi=150)
    ax = fig.add_axes([0.03, 0.135, 0.94, 0.72], facecolor=bg)
    ax.set_aspect("equal")
    ax.set_xlim(-9.1, 8.45)
    ax.set_ylim(-3.72, 4.19)
    ax.set_axis_off()
    area = gaussian_filter((ground & ~wall).astype(float), 0.94)
    ax.contourf(x, y, area, levels=[0.46, 1.1], colors=["#1D3648"])
    ax.contour(x, y, area, levels=[0.46], colors=["#607D91"], linewidths=0.88)
    for xx in range(-8, 9):
        ax.plot([xx, xx], [-3.45, 3.98], color="#CDE3ED", lw=0.4, alpha=0.085)
    for yy in range(-3, 4):
        ax.plot([-8.9, 8.1], [yy, yy], color="#CDE3ED", lw=0.4, alpha=0.085)
    cuts = [0, 22.35, 48.55, 73.65, len(track) / 50]
    for i, color in enumerate(colors):
        segment = xy[round(cuts[i] * 50) : round(cuts[i + 1] * 50) + 1]
        if i < 3:
            ax.plot(*segment.T, color=bg, solid_capstyle="round", lw=5.6)
        ax.plot(
            *segment.T,
            color=color,
            solid_capstyle="round",
            lw=3.0,
            ls=(0, (4, 3)) if i == 3 else "-",
        )

    def arrow(t, idx):
        j = round(t * 50)
        v = xy[j + 9] - xy[j - 9]
        v /= np.linalg.norm(v)
        pts = np.array([[0.18, 0], [-0.12, 0.145], [-0.068, 0], [-0.12, -0.145]])
        rot = np.array([v, [-v[1], v[0]]])
        ax.add_patch(
            Polygon(
                xy[j] + pts @ rot, facecolor=colors[idx], edgecolor=bg, lw=1.1, zorder=5
            )
        )

    for t, idx in [
        (4, 0),
        (13.5, 0),
        (21, 0),
        (29, 1),
        (41, 1),
        (46, 1),
        (53, 2),
        (57, 2),
        (67, 2),
        (76, 3),
        (84, 3),
        (92, 3),
    ]:
        arrow(t, idx)
    # Keep the measured coordinates on both traversals of the same central aisle.
    for i, t in enumerate([9, 35, 62, 88]):
        p = xy[t * 50]
        bias = [0.53, 0, 0, -0.53][i]
        if bias:
            ax.plot([p[0]] * 2, [p[1], p[1] + bias], lw=1.1, color=colors[i])
        ax.scatter(
            p[0], p[1] + bias, s=272, color=colors[i], edgecolor=bg, lw=1.5, zorder=6
        )
        ax.text(
            p[0],
            p[1] + bias,
            str(i + 1),
            fontsize=10,
            color=bg,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=7,
        )
    start, stop = xy[0], xy[-1]
    ax.scatter(*start, s=80, color=colors[0], edgecolor=bg, lw=1.1, zorder=8)
    ax.scatter(
        *stop, s=58, marker="s", color=colors[-1], edgecolor=bg, lw=1.1, zorder=9
    )
    ax.text(-8.61, 0.46, "Start", color=colors[0], size=10.5, fontweight="bold")
    ax.text(-8.61, -0.24, "End", color=colors[3], size=10.5, fontweight="bold")
    fig.text(
        0.037,
        0.916,
        "Go2 in Sponza",
        color=ink,
        size=21,
        fontweight="bold",
        va="center",
    )
    fig.text(
        0.960,
        0.916,
        f"{dist:.2f} m     /     {len(track) / 50:.2f} s     /     3 turns",
        ha="right",
        va="center",
        color=gray,
        size=13,
    )
    labels = ["Central aisle", "North arcade", "South arcade", "Return"]
    for i, start in enumerate([0.047, 0.294, 0.543, 0.795]):
        fig.text(
            start,
            0.073,
            str(i + 1),
            ha="center",
            va="center",
            color=bg,
            fontsize=10.5,
            fontweight="bold",
            bbox={"boxstyle": "circle,pad=.32", "fc": colors[i], "ec": "none"},
        )
        fig.text(
            start + 0.023,
            0.073,
            labels[i],
            color=ink,
            size=12.5,
            weight="medium",
            va="center",
        )
    fig.savefig(out, facecolor=bg)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    draw(args.model, args.out)
