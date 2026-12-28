"""Publication figures for the profile study."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cg import OUT
from rx_stats import load


def plot():
    s = load("summary")["scores"]
    colors = ["#899FAE", "#CA702B", "#007669", "#295489"]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(5)
    for i, (k, name) in enumerate(
        [
            ("blind", "Circular plan"),
            ("static", "Initial profile"),
            ("full", "Dynamic + pressure"),
            ("ppo", "Dynamic + PPO"),
        ]
    ):
        v = np.array(s[k]["shape"]) * 500 / s[k]["n"]
        bars = ax.bar(x + (i - 1.5) * 0.212, v, width=0.19, color=colors[i], label=name)
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
    ax.set_xticks(x, ["Cylinder", "64-gon", "1% oval", "4% oval", "Hexagon"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Strict success (%)")
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "outline.png", dpi=190)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (k, name) in enumerate(
        [
            ("full", "MuJoCo feedback"),
            ("cross_fb", "Bullet fixed"),
            ("track_fb", "Bullet retimed"),
            ("track_all", "Bullet retimed, PPO"),
        ]
    ):
        v = np.array(s[k]["friction"]) * 500 / s[k]["n"]
        bars = ax.bar(x + (i - 1.5) * 0.215, v, width=0.20, color=colors[i], label=name)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_xticks(x, ["1.2 / 2.0", "1.2 / 1.5", "1.1 / 2.0", "1.0 / 2.0", "1.2 / 3.0"])
    ax.set_xlabel("Sliding coefficient / rolling parameter (mm)")
    ax.set_ylabel("Strict success (%)")
    ax.set_ylim(0, 90)
    ax.legend(
        ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=9
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "timing.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    plot()
