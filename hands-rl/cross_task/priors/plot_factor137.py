"""Show attribution uncertainty and paired training seed dispersion separately."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent


def read(name):
    with (D / name).open() as f:
        return list(csv.DictReader(f))


fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
colors = ("#00675e", "#a34525", "#504c9e")
for j, m in enumerate(("1.1", "1.2")):
    data = [r for r in read("attribution137.csv") if r["mu"] == m][:3]
    mid, l, h = np.array([[float(r[k]) for k in ("pp", "lo", "hi")] for r in data]).T
    y = np.arange(3) + j * 0.23
    a.hlines(y, l, h, color=colors[j], lw=2)
    a.scatter(mid, y, c=colors[j], s=28, zorder=3, label=f"μ = {m}")
a.set(
    yticks=np.arange(3) + 0.115,
    yticklabels=["Mount", "Network hint", "Feedback hint"],
    ylim=(2.9, -0.55),
    xlabel="Allocated change (pp)",
)
a.legend(ncol=2, loc="lower left", frameon=False, fontsize=8)
for j, seed in enumerate(("1911", "1912", "1913")):
    values = [
        float(r["s" + seed]) for r in read("low121_pairs.csv") if r["arm"] == "native"
    ]
    b.scatter(values, np.arange(6) + j * 0.18, c=colors[j], s=23, zorder=3, label=seed)
b.set(
    yticks=np.arange(6) + 0.18,
    yticklabels=["Navigation", "Grasp", "Grasp cycle", "Hopper", "Walker", "Macro"],
    ylim=(5.9, -0.55),
    xlabel="Tight minus default (pp)",
    xlim=(-12, 66),
)
b.legend(loc="lower right", frameon=False, fontsize=8)
for ax, title in (
    (a, "A   One reading, three pathways"),
    (b, "B   SAC-TR threshold contrast"),
):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.axvline(0, color="#889398", lw=1, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "right", "top"]].set_visible(False)
fig.savefig(D / "factor137.png", dpi=175)
