"""Matched outcomes by collision model and post-grasp command cadence."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent


def read(name):
    with (D / f"{name}142.csv").open() as f:
        return list(csv.DictReader(f))


fig, (a, b) = plt.subplots(
    1,
    2,
    figsize=(10, 3.3),
    layout="constrained",
    gridspec_kw={"width_ratios": [1.4, 1]},
)
z = read("contour")
names = ["round", "32", "polygon", "128", "mild", "fillet90"]
x = np.arange(len(names))
for j, (key, label, c) in enumerate(
    [
        ("pose14", "Pose 14", "#94b1c3"),
        ("pose0", "Pose 0", "#244d67"),
        ("bit", "Material bit", "#ce5725"),
    ]
):
    a.bar(
        x + (j - 1) * 0.26,
        [sum(int(r[key]) for r in z if r["shape"] == s) for s in names],
        width=0.24,
        color=c,
        label=label,
    )
a.set_xticks(x, ["Cylinder", "32", "64", "128", "Ellipse", "Fillet"])
a.set(
    title="Matched initial states, 26 mm",
    ylabel="Successes out of 192",
    ylim=(0, 188),
    xlabel="Native cylinder and mesh variants",
)
a.legend(frameon=False, ncol=3, fontsize=8, loc="upper center")
z = read("phase")
for j, (mode, label, c) in enumerate(
    [("0", "Static", "#244d67"), ("3", "History + forecast", "#ce5725")]
):
    b.bar(
        np.arange(3) + (j - 0.5) * 0.34,
        [
            sum(
                int(r["native_gap"]) for r in z if r["phase"] == s and r["mode"] == mode
            )
            for s in ["-1", "0", "1"]
        ],
        width=0.32,
        color=c,
        label=label,
    )
b.set_xticks(range(3), ["2 ms", "4 ms / A", "4 ms / B"])
b.set(
    title="Fixed 1 ms physics step",
    ylabel="Cases losing support out of 16",
    ylim=(0, 21),
    xlabel="Command refresh after 600 ms",
)
b.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(D / "panel142.png", dpi=165)
