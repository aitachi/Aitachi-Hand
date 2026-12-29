"""Paper panels for the matched purchase comparison."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent


def read(tag):
    with (D / (tag + "139.csv")).open() as f:
        return list(csv.DictReader(f))


a = read("allocation")
s = read("strata")
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 2.7), layout="constrained")
x = np.array([int(r["successes"]) for r in a])
ax.bar(x, [float(r["probability"]) * 100 for r in a], color="#77a6bf")
ax.axvline(157, c="#bf5326", label="Detector")
ax.axvline(159, c="#173951", ls="--", label="Fixed prior")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set(
    xlabel="Successes out of 576",
    ylabel="Probability (%)",
    title="Random allocation at equal cost",
)
for i, c in enumerate(["#bf5326", "#173951"]):
    bx.bar(
        np.arange(4) + 0.34 * (i - 0.5),
        [
            int(r["selected_wins"]) - int(r["selected_losses"])
            for r in s[4 * i : 4 * i + 4]
        ],
        0.32,
        label=["Sliding 1.1", "Sliding 1.2"][i],
        color=c,
    )
bx.set_xticks(range(4), ["2.1", "2.4", "2.8", "3.1"])
bx.axhline(0, lw=0.8, c="black")
bx.set(
    xlabel="Rolling coefficient (mm)",
    ylabel="Net successes per 72",
    title="Detector versus fixed prior",
)
bx.legend(frameon=False, fontsize=8, loc="lower right")
for a in [ax, bx]:
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(D / "gate139.png", dpi=170)
