"""Plot interval activation rates for one seed. No error bars across optimizer steps."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

D = Path(__file__).resolve().parent
with (D / "activation125.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained", sharey=True)
for ax, limit in zip(axes, ["0.01", "0.001"]):
    ax.set_title(f"KL limit {limit}", loc="left", color="#153348", weight="bold")
    for task, label, c, marker in zip(
        ["nav", "grasp", "graspseq", "hopper", "walker"],
        ["Navigation", "Grasp", "Grasp cycle", "Hopper", "Walker"],
        ["#4577ac", "#cf6226", "#7c4b91", "#008879", "#183446"],
        ["o", "v", "s", "^", "D"],
    ):
        block = [r for r in rows if r["limit"] == limit and r["task"] == task]
        ax.plot(
            [int(r["updates"]) / 1000 for r in block],
            [float(r["last_fraction"]) for r in block],
            label=label,
            color=c,
            marker=marker,
            ms=3,
            lw=1.7,
        )
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(-0.04, 1.07)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Actor proposals (thousands)")
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=6)
axes[0].set_ylabel("Proposals backtracked")
axes[1].legend(loc="lower right", frameon=False, fontsize=9)
fig.savefig(D / "activation125.png", dpi=144)
