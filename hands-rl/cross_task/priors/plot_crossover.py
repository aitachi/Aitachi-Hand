"""Use archived controls to visualize the direction change and rate saturation."""

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent
f, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
ink = "#153348"
teal = "#087568"
amber = "#b74f23"
for ax in (a, b):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=ink)
    ax.grid(axis="y", alpha=0.23)
    ax.set_axisbelow(True)
c = np.genfromtxt(D / "cross_wait.csv", delimiter=",", skip_header=1, usecols=(1, 2, 3))
a.set_title(
    "A   The sign follows the reset panel", loc="left", weight="bold", color=ink, pad=15
)
for j, (label, color) in enumerate(
    zip(["First starts", "Second starts", "Fresh starts"], [amber, teal, ink])
):
    idx = [[0, 1], [2, 3], [7]][j]
    vals = c[idx]
    x = [0, 1] if j < 2 else [2]
    a.errorbar(
        np.array(x) + [-0.09, 0.09, 0][j],
        vals[:, 0],
        yerr=np.abs(vals[:, 1:].T - vals[:, 0]),
        fmt="o",
        color=color,
        label=label,
        capsize=4,
        lw=2,
    )
a.axhline(0, color=ink, lw=0.8)
a.set_xticks([0, 1, 2], ["Policy group 1", "Policy group 2", "Fresh policies"])
a.set_ylabel("3 mm minus 2 mm success (pp)")
a.legend(
    loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=9
)
b.set_title(
    "B   KL feedback reaches its ceiling", loc="left", weight="bold", color=ink, pad=15
)
r = json.loads(gzip.decompress((D / "ramp.json.gz").read_bytes()))
for (task, m, s, n, v), trace in r:
    if s != 1511:
        continue
    color, style, name, lw = {
        "ppo": (ink, "-", "Baseline", 1.5),
        "mean": ("#657989", ":", "Mean", 2),
        "drift": (teal, "-", "KL", 4),
        "ramp": (amber, "--", "Ramp", 1.7),
    }[m]
    b.plot(
        np.arange(1, 38),
        np.array(trace)[:, 0] * 1000,
        style,
        color=color,
        label=name,
        lw=lw,
        zorder=6 if m == "ramp" else 4,
    )
b.set_ylim(0.22, 1.02)
b.set_ylabel("Learning rate × 1,000")
b.set_xlabel("Walker update")
b.set_xticks([1, 6, 12, 18, 24, 30, 37])
b.legend(
    loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=4, frameon=False, fontsize=9
)
f.savefig(D / "crossover.png", dpi=150)
