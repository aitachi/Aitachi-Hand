"""Screening and confirmation are deliberately shown separately."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent


def read(name):
    with (D / f"{name}141.csv").open() as f:
        return list(csv.DictReader(f))


fig, (a, b) = plt.subplots(1, 2, figsize=(9, 2.95), layout="constrained")
x = np.arange(2)
for h, c in enumerate(["#527490", "#02776b"]):
    data = [
        int(r["hits"])
        for r in read("range")
        if r["range"] != "all" and r["arm"] == ["original", "diameter"][h]
    ]
    a.bar(
        x + 0.34 * (h - 0.5),
        data,
        width=0.32,
        label=["Original", "By diameter"][h],
        color=c,
    )
a.set_xticks(x, ["2.1 and 2.4", "2.8 and 3.1"])
a.set(
    title="Policy seeds 55 and 110",
    xlabel="Rolling coefficient (mm)",
    ylabel="Successes / 256",
    ylim=(0, 125),
)
a.legend(frameon=False, fontsize=8, ncol=2)
for rule, c in [("selective", "#02776b"), ("uniform", "#a4431e")]:
    data = [r for r in read("check") if r["arm"] == rule]
    x = np.array([float(r["error"]) * 100 for r in data])
    y = np.array([[float(r[k]) for r in data] for k in ["net_pp", "lo", "hi"]])
    b.plot(x, y[0], marker="o", color=c, label=rule.capitalize())
    b.fill_between(x, y[1] - 0.5, y[2] - 0.5, color=c, alpha=0.12)
b.axhline(0, color="grey", lw=0.8)
b.legend(frameon=False, fontsize=8)
b.set(
    title="New starts, policy seeds 22 and 44",
    xlabel="Binary measurement error (%)",
    ylabel="Net gain vs hybrid (pp)",
)
for ax in [a, b]:
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(D / "panel141.png", dpi=180)
