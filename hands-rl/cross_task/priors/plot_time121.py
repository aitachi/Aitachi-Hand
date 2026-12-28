"""Plot fixed denominators for acquisition opportunity and load-window failures."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

D = Path(__file__).resolve().parent


def get(tag):
    with (D / f"{tag}.csv").open() as f:
        return list(csv.DictReader(f))


fig, (ax, b) = plt.subplots(1, 2, figsize=(10.7, 3.95), layout="constrained")
ink = "#19364b"
blue = "#33759f"
red = "#b94e25"
for a in ax, b:
    a.spines[["top", "right", "left"]].set_visible(False)
    a.tick_params(length=0, pad=6, colors=ink)
    a.grid(axis="y", alpha=0.23)
    a.set_axisbelow(True)
    a.yaxis.set_major_formatter(PercentFormatter(100))
r = get("ladder122")
x = np.arange(6)
ax.set_title(
    "A   When a reading can still arrive", loc="left", weight="bold", color=ink
)
for j, (key, title) in enumerate(
    [
        ("eligible", "Reached call five"),
        ("alerts", "Read on alert"),
        ("gate", "Succeeded with gate"),
    ]
):
    ax.bar(
        x + (j - 1) * 0.26,
        [int(z[key]) * 100 / 216 for z in r],
        width=0.25,
        color=[blue, red, ink][j],
        label=title,
    )
ax.set_xticks(x, [f"{float(z['mu']):.2f}" for z in r])
ax.set_xlabel("Sliding friction")
ax.set_ylim(0, 100)
ax.legend(
    loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=3, frameon=False, fontsize=8
)
r = [z for z in get("fine122") if z["engine"] == "elliptic_4_2"]
b.set_title("C   Long averages hide load errors", loc="left", weight="bold", color=ink)
x = np.arange(3)
for j, (key, title) in enumerate(
    [("worst_window_error", "Worst 80 ms window"), ("worst_480ms_error", "Full 480 ms")]
):
    v = [100 * float(z[key]) for z in r]
    bars = b.bar(x + (j - 0.5) * 0.31, v, width=0.3, color=[red, blue][j], label=title)
    b.bar_label(bars, fmt="%.1f%%", padding=10, fontsize=9)
b.set_xticks(x, ["2", "1/2", "1/4"])
b.set_xlabel("Integration step (ms), commands every 2 ms")
b.set_ylim(0, 119)
b.axhline(5, color=ink, ls="--", lw=1, label="5% tolerance")
b.legend(
    loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=3, frameon=False, fontsize=8
)
fig.savefig(D / "time121.png", dpi=145)
