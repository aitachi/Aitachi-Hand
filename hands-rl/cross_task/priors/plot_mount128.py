"""Plot sensitivity intervals, keeping different evaluation populations separate."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent


def read(path):
    with (D / path).open() as f:
        return list(csv.DictReader(f))


fig, axes = plt.subplots(1, 2, figsize=(10, 3.35), layout="constrained")
for ax, rows, label in zip(
    axes,
    [read("ties128.csv"), read("confirm129.csv")[:6]],
    ["A    Full panel (2,304)", "B    Active subset replication (576)"],
):
    v = np.array([[float(r[k]) for k in ("delta_pp", "lo", "hi")] for r in rows])
    ax.axvline(0, color="#697d8a", lw=1)
    for i, (m, l, h) in enumerate(v):
        col = "#006e69" if m > 0 else "#af502a"
        ax.plot([l, h], [i, i], c=col, lw=2)
        ax.scatter(m, i, color=col, zorder=3)
    ax.set(
        yticks=range(6),
        yticklabels=[r.get("priority", r.get("tie_order")) for r in rows],
        xlabel="Exact minus blind (percentage points)",
        ylabel="Priority among tied mounts",
        ylim=(5.6, -0.6),
    )
    ax.set_title(label, loc="left", fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
fig.savefig(D / "mount128.png", dpi=175)
