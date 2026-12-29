"""Paired seed contrasts and intervention rates."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent
with (D / "fix118.csv").open() as f:
    rows = list(csv.DictReader(f))
tasks = ("nav", "grasp", "graspseq", "hopper", "walker")
fig, (a, b) = plt.subplots(
    1,
    2,
    figsize=(10, 3.1),
    layout="constrained",
    gridspec_kw={"width_ratios": [1.55, 1]},
)
pal = ["#006b6c", "#c45931", "#5c539d"]
a.axvline(0, c="#82929d", lw=1)
for j, s in enumerate((1201, 1202, 1203)):
    data = [
        next(r for r in rows if r["task"] == t and int(r["seed"]) == s) for t in tasks
    ]
    x = [float(r["native_tr"]) - float(r["native_sac"]) for r in data]
    a.scatter(
        x + [np.mean(x)],
        np.arange(6) + (j - 1) * 0.19,
        c=pal[j],
        s=27,
        label=str(s),
        zorder=3,
    )
    b.scatter(
        [100 * float(r["backtracks"]) / float(r["updates"]) for r in data],
        np.arange(5) + (j - 1) * 0.19,
        c=pal[j],
        s=27,
    )
a.set(
    yticks=range(6),
    yticklabels=["Navigation", "Grasp", "Grasp cycle", "Hopper", "Walker", "Macro"],
    xlabel="SAC-TR minus SAC (percentage points)",
    xlim=(-90, 110),
)
b.set(yticks=[], xlabel="Proposals backtracked (%)", xlim=(45, 100))
a.legend(loc="lower right", fontsize=8, frameon=False)
for ax, t in zip((a, b), ("Native success by seed", "KL limit 0.01")):
    ax.set_title(t, loc="left", fontweight="bold")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.set_ylim(5.6, -0.6)
    ax.tick_params(axis="y", length=0)
fig.savefig(D / "cpu133.png", dpi=175)
