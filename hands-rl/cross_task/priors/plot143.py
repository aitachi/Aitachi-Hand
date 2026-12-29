"""Matched geometry effects and load losses at fixed physics cadence."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent


def read(name):
    with (D / f"{name}143.csv").open() as f:
        return list(csv.DictReader(f))


fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
z = read("orient")
for i, r in enumerate(z):
    v, l, h = [float(r[k]) for k in ("pp", "lo", "hi")]
    c = "#17635b" if v > 0 else "#b74c25"
    a.plot([l, h], [6 - i] * 2, color=c, lw=2)
    a.scatter(v, 6 - i, color=c, s=25)
a.axvline(0, color="#7a8286", lw=0.8)
a.set_yticks(
    range(7),
    [
        "128 / half",
        "128 / zero",
        "64 / half",
        "64 / zero",
        "32 / half",
        "32 / zero",
        "Cylinder",
    ],
)
a.set(
    title="Material rule versus pose 0",
    xlabel="Success change (percentage points)",
    xlim=(-90, 90),
)
rows = read("servo")
for phase, name, c in [
    ("-1", "2 ms", "#17635b"),
    ("0", "4 ms even", "#b74c25"),
    ("1", "4 ms odd", "#445971"),
]:
    x = np.array([0.75, 1, 1.25])
    y = [
        sum(
            int(z["native_gap"])
            for z in rows
            if z["phase"] == phase and float(z["scale"]) == k
        )
        for k in x
    ]
    b.plot(x, y, marker="o", color=c, label=name)
b.set(
    title="Cases losing support out of 16",
    xlabel="Position gain multiplier",
    ylim=(0, 16),
    xticks=x,
    yticks=range(0, 17, 4),
)
b.legend(frameon=False, fontsize=8, loc="upper left")
for ax in [a, b]:
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(D / "panel143.png", dpi=170)
