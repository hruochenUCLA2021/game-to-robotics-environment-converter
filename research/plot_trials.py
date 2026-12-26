"""Draw the README figure from the committed per-seed CSV without loading any models."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator

DATA = Path(__file__).resolve().parents[1] / "evidence"


def main():
    with (DATA / "trials.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    ink, muted, line = "#152a3b", "#445f70", "#dbe3e9"
    colors = ("#045f9f", "#00836b")
    fig = plt.figure(figsize=(11.4, 5.75), dpi=160, facecolor="white")
    ax = fig.add_axes([0.13, 0.17, 0.63, 0.60])
    fig.text(
        0.042,
        0.905,
        "Same floor, different collision partitions",
        size=20,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.042,
        0.84,
        "Unitree Go2   /   9.1 m straight route   /   MuJoCo 3.9.0   /   10 starts per policy and surface",
        size=11,
        color=muted,
    )
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.52, 3.52)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(FixedLocator(range(0, 61, 10)))
    ax.tick_params(axis="x", length=0, pad=7, labelsize=10, labelcolor=muted)
    ax.set_xlabel("Simulated time (s)", labelpad=7, color=muted, fontsize=10)
    ax.spines[:].set_visible(False)
    ax.axvspan(25.72, 60, facecolor="#f5f8fa")
    for t in range(0, 61, 10):
        ax.axvline(t, lw=0.75, color=line)
    ax.axvline(25.72, ls=(0, (4, 3)), lw=1.3, color="#b15324")
    ax.text(
        25.72,
        3.60,
        "25.72 s cutoff",
        ha="center",
        color="#a04d1d",
        size=10,
        weight="bold",
    )
    for x, s in ((-5.2, "Boxes"), (68, "By cutoff"), (78, "By 60 s")):
        ax.text(x, 3.60, s, ha="center", color=muted, size=10, weight="bold")
    for group, tiles in enumerate((1, 6, 96, 1536)):
        y = 3 - group
        ax.text(
            -5.2,
            y,
            f"{tiles:,}",
            ha="center",
            va="center",
            size=13,
            weight="bold",
            color=ink,
        )
        ax.plot([-8.7, 82.3], [y - 0.50] * 2, color=line, lw=0.85, clip_on=False)
        for j, name in enumerate(("v5", "v6")):
            selected = [
                row
                for row in rows
                if int(row["tiles"]) == tiles and row["model"] == "flat_policy_" + name
            ]
            if len(selected) != 10:
                raise ValueError(f"Incomplete data for {name} on {tiles} boxes")
            cy = y + 0.208 - j * 0.416
            ax.text(
                -0.85,
                cy,
                name,
                ha="right",
                va="center",
                size=10,
                weight="bold",
                color=colors[j],
            )
            for idx, row in enumerate(selected):
                hit = row["at60"] == "reached"
                x = float(row["t_end_s"])
                offset = (idx - 4.5) * 0.030
                ax.scatter(
                    x,
                    cy + offset,
                    s=14 if hit else 60,
                    marker="o" if hit else "x",
                    color=colors[j] if hit else "#ae411d",
                    lw=0 if hit else 2,
                    zorder=5,
                )
            for x, field in ((68, "early"), (78, "at60")):
                count = sum(r[field] == "reached" for r in selected)
                ax.text(
                    x,
                    cy,
                    f"{count}/10",
                    size=11,
                    color=colors[j],
                    weight="bold",
                    va="center",
                    ha="center",
                )
    fig.text(
        0.042,
        0.033,
        "Each dot marks an arrival. Vertical offsets separate the ten seeds. The cross marks the run still unfinished at 60 s.",
        fontsize=9.6,
        color=muted,
    )
    fig.savefig(
        DATA / "trials.png",
        metadata={"Software": "Game-to-Robotics Environment Converter"},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
