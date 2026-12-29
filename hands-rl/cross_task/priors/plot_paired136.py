"""Display paired contrasts with their uncertainty, not relative improvement."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent
with (D / "paired136.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(
    1, 2, figsize=(10, 3.3), layout="constrained", sharex=True, sharey=True
)
for ax, mu in zip(axes, (1.1, 1.2)):
    records = [r for r in rows if float(r["mu"]) == mu]
    ax.axvline(0, c="#a1acb5", lw=1)
    for j, (keys, label, color) in enumerate(
        (
            (("vs_prior_pp", "lo", "hi"), "vs no reading", "#a34525"),
            (("vs_random_pp", "random_lo", "random_hi"), "vs random half", "#00675e"),
        )
    ):
        m, l, h = np.array([[float(r[k]) for k in keys] for r in records]).T
        y = np.arange(5) + 0.24 * j
        ax.hlines(y, l, h, color=color, lw=2)
        ax.scatter(m, y, color=color, s=21, zorder=3, label=label)
    ax.set(
        yticks=np.arange(5) + 0.12,
        yticklabels=["Exact", "0.10 mm", "0.25 mm", "0.25 mm + late", "0.50 mm"],
        xlabel="Targeted purchase advantage (pp)",
        ylim=(4.55, -0.5),
    )
    ax.set_title(f"Sliding friction {mu}", loc="left", fontweight="bold")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].legend(
    loc="lower left", bbox_to_anchor=(0, 1.09), frameon=False, ncol=2, fontsize=9
)
fig.savefig(D / "paired136.png", dpi=170)
