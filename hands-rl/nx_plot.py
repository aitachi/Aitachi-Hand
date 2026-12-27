"""Plots for the second study."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cg import OUT
from nx_stats import SEEDS, rows


def plots():
    r = rows("results")
    fig, ax = plt.subplots(figsize=(8.9, 4.2))
    tags = ["ppo", "final", "lock", "unseen", "repeat", "pool"]
    labels = [
        "Linear sensor model",
        "Four probes + reselection",
        "Selected brake",
        "Unseen sizes",
        "Unseen sizes, repeat",
        "Pooled fixture law",
    ]
    ax.axvline(0, linestyle="--", color="#7e949a")
    for i, k in enumerate(tags):
        p = r["paired"][k]
        a, b = p["ci"]
        col = "#007669" if a > 0 else "#3265a4"
        ax.plot([a, b], [i, i], lw=3, color=col)
        ax.scatter(p["delta"], i, s=65, zorder=3, color=col)
        ax.text(8.3, i, f"{p['delta']:+.2f} pp", va="center")
    ax.set(
        yticks=range(len(tags)),
        yticklabels=labels,
        xlim=(-8, 11),
        xlabel="PPO minus matched feedback  (percentage points)",
        ylim=(5.6, -0.6),
    )
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "paired_ppo.png", dpi=190)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    a = (
        np.mean(
            [
                np.array([v["ok"] for v in rows(f"lock_{s}")]).reshape(7, 5, 10)
                for s in SEEDS
            ],
            axis=(0, 3),
        ).T
        * 100
    )
    ax.imshow(a, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set(
        xticks=range(7),
        xticklabels=[f"{d} mm" for d in range(25, 32)],
        yticks=range(5),
        yticklabels=["1.2 / 2.0", "1.2 / 1.5", "1.1 / 2.0", "1.0 / 2.0", "1.2 / 3.0"],
    )
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            f"{v:.0f}%",
            va="center",
            ha="center",
            color="white" if v > 55 else "#112d44",
            weight="bold",
        )
    ax.set_ylabel("Sliding / rolling (mm)")
    ax.tick_params(length=0, pad=8)
    fig.tight_layout()
    fig.savefig(OUT / "locked.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    plots()
