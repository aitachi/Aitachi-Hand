"""Conditional evaluation uncertainty versus calibration sensitivity."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent

fig, axes = plt.subplots(1, 2, figsize=(10, 3.15), layout="constrained", sharex=True)
for ax, (tag, panel) in zip(axes, [("transfer131", 131), ("repeat132", 132)]):
    with (D / (tag + ".csv")).open() as f:
        data = {
            r["mode"]: r
            for r in csv.DictReader(f)
            if r["subset"] == "all" and r["fit"] == "endpoint"
        }
    refit = np.loadtxt(D / f"refit{panel}.csv", skiprows=1, delimiter=",")
    ax.axvline(0, color="#87969d", lw=1)
    for i, m in enumerate(["nearest", "linear", "target", "target_near", "refit"]):
        if m == "refit":
            lo, mid, hi = np.percentile(refit[:, 0], [2.5, 50, 97.5])
            color = "#b84a24"
        else:
            mid, lo, hi = [float(data[m][k]) for k in ("delta_pp", "lo", "hi")]
            color = "#006d6b"
        ax.plot([lo, hi], [i, i], lw=2, color=color)
        ax.scatter(mid, i, s=30, color=color, zorder=3)
    ax.set(
        yticks=range(5),
        yticklabels=[
            "All / nearest",
            "All / linear",
            "Half / linear",
            "Half / nearest",
            "Refit half / nearest",
        ],
        ylim=(4.5, -0.5),
        xlabel="Change from no reading (pp)",
    )
    ax.set_title(
        f"Panel {panel}  ·  {data['nearest']['cases']} decisions",
        loc="left",
        fontweight="bold",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
fig.savefig(D / "transfer131.png", dpi=180)
