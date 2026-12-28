"""Mechanism and estimands are separated to avoid pooling repeated approaches."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent


def data(name):
    with (D / name).open() as f:
        return list(csv.DictReader(f))


x = data("opportunity127.csv")
y = data("contrast127.csv")[:5]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.25), layout="constrained")
pal = ["#b3532f", "#00776f"]
for i in range(2):
    v = [int(r["chosen_bad"]) for r in x[i::2]]
    bars = a.barh(
        np.arange(4) + 0.34 * i, v, 0.32, color=pal[i], label=f"μ = {1 + 0.2 * i:.1f}"
    )
    a.bar_label(bars, padding=3, fontsize=9)
a.set(
    yticks=np.arange(4) + 0.17,
    yticklabels=["Round", "Fillet90", "Oval", "Fillet65"],
    xlim=(0, 45),
    xlabel="Failed before first action / 45 approaches",
)
a.legend(frameon=False, loc="upper right")
a.set_title("A    Irreversible failures", loc="left", fontweight="bold")
b.axvline(0, c="#8a959d", lw=1)
for i, r in enumerate(y):
    b.plot([float(r["lo"]), float(r["hi"])], [i, i], color=pal[1], lw=2)
    b.scatter(float(r["delta_pp"]), i, color="#132e48", zorder=4)
b.set(
    yticks=range(5),
    yticklabels=["Early", "Network", "Feedback", "Late", "Noisy"],
    ylim=(-0.6, 4.6),
    xlabel="Success difference vs fixed (pp, 95% interval)",
)
b.set_title("B    Rolling hint interventions", loc="left", fontweight="bold")
for ax in a, b:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
fig.savefig(D / "early127.png", dpi=170)
