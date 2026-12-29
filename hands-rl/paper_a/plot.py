"""Build figures from reproducible summary files."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze import D


def read(f):
    with (D / (f + ".csv")).open() as h:
        return list(csv.DictReader(h))


teal = "#08786d"
navy = "#193953"
rust = "#c45228"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": navy,
        "axes.edgecolor": "#a0afbc",
    }
)


def save(fig, name):
    fig.tight_layout(w_pad=2.6)
    fig.savefig(D / (name + ".png"), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(10, 3.45))
for ax, comp, title in zip(
    axes,
    ["matched", "measure"],
    ["A   Same number of requests", "B   Always request"],
    strict=True,
):
    data = [
        json.loads((D / (n + "tests.json")).read_text())[comp]
        for n in ["", "replication_"]
    ]
    ax.axvline(0, color=navy, lw=1)
    for j, (r, col) in enumerate(zip(data, [teal, rust], strict=True)):
        x = np.array(r["seed_deltas"]) * 100
        y = 1 - j
        ax.scatter(x, y + np.linspace(-0.13, 0.13, 10), color=col, alpha=0.52, s=22)
        ax.plot(np.array(r["bootstrap95"]) * 100, [y + 0.25] * 2, color=col, lw=2)
        ax.scatter(x.mean(), y + 0.25, color=col, marker="D", s=40)
        ax.text(
            x.mean(),
            y + 0.39,
            f"{x.mean():+.2f}",
            color=col,
            ha="center",
            weight="bold",
        )
    ax.set(
        yticks=[1, 0],
        yticklabels=["First", "Repeat"],
        ylim=(-0.35, 1.75),
        xlabel="Router minus comparator (percentage points)",
        title=title,
    )
save(fig, "effects")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
r = [a for a in read("results") if a["sensor"] == "noisy" and a["algorithm"] == "ppo"]
x = np.array([float(t["price"]) * 100 for t in r])
for k, label, col in [
    ("measure", "Always request", navy),
    ("gate", "Router", teal),
    ("matched", "Random subset", rust),
]:
    axes[0].plot(
        x, [float(t[k]) * 100 for t in r], ".-", ms=10, lw=2, label=label, color=col
    )
axes[0].set(
    title="A   Noisy sensor",
    xlabel="Request price (success points)",
    ylabel="Net score × 100",
)
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
r = [a for a in read("decomposition") if a["task"] == "macro"]
for k, label, col in [
    ("J", "Empirical headroom", navy),
    ("L", "Transfer regret", rust),
]:
    axes[1].plot(
        x, [float(t[k]) * 100 for t in r], ".-", ms=10, lw=2, label=label, color=col
    )
axes[1].set(
    title="B   Hindsight decomposition",
    xlabel="Request price (success points)",
    ylabel="Percentage points",
)
axes[1].legend(frameon=False, fontsize=8, loc="center right")
save(fig, "costs")

r = read("timing")[:-1]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.45))
for ax, k, title in zip(
    axes,
    ["equiv", "timing"],
    ["A   Prior minus exact", "B   Early minus late"],
    strict=True,
):
    if k == "equiv":
        ax.axvspan(-2, 2, color="#daefec")
    ax.axvline(0, lw=1, color=navy)
    for j, t in enumerate(r):
        lo, m, hi = [100 * float(t[k + "_" + col]) for col in ["lo90", "delta", "hi90"]]
        ax.plot([lo, hi], [j, j], lw=2, color=teal)
        ax.scatter(m, j, color=navy, s=36, zorder=3)
    ax.set(
        yticks=range(5),
        yticklabels=["Navigation", "Hopper", "Grasp", "Grasp cycle", "Walker"],
        ylim=(4.5, -0.5),
        xlabel="Success difference (percentage points)",
        title=title,
    )
save(fig, "timing")
