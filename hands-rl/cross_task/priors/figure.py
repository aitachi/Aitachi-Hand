"""Render success of matched information schedules and the residual ablations."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

d = Path(__file__).resolve().parent
with (d / "sense.csv").open() as f:
    rows = [x for x in csv.DictReader(f) if x["stratum"] == "all"]
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.25), layout="constrained")
x = np.arange(3)
for i, (key, label, color) in enumerate(
    [
        ("prior", "Prior", "#136858"),
        ("exact", "Exact", "#283c58"),
        ("both", "Noisy + late", "#bc5836"),
    ]
):
    y = [100 * int(r[key]) / int(r["n"]) for r in rows]
    left.bar(x + (i - 1) * 0.24, y, width=0.23, color=color, label=label)
left.legend(ncol=3, frameon=False, fontsize=8, loc="upper center")
left.set_ylim(0, 83)
left.set_xticks(x, ["A / broad", "B / target", "C / transfer"])
left.set_ylabel("Strict success (%)")
left.set_title("Information schedule", loc="left", weight="bold")
a = json.loads((d / "../../geometry/fallback.json").read_text())
assert len({tuple(k) for k, v in a}) == len(a) == 180
b = np.array([[r[0] for r in v] for k, v in a])
z = b.mean(0) * 100
print(
    "fallback",
    b.sum(0),
    "discordant",
    np.sum(b[:, 3] > b[:, 2]),
    np.sum(b[:, 3] < b[:, 2]),
)
for i in [1, 2, 3]:
    print(i, np.sum([[r[0] for r in v] for k, v in a if k[4] == i], 0))
names = [
    "Immediate",
    "Wait 1 / nominal",
    "Wait 4 / nominal",
    "Wait 4 / prior",
    "Wait 4 / prior + noise",
    "Wait 8 / prior",
    "Prior only",
]
y = z[[1, 5, 2, 3, 4, 6, 0]]
right.barh(
    range(7),
    y,
    color=["#283c58", "#bc5836", "#bc5836", "#136858", "#136858", "#136858", "#136858"],
)
right.set_yticks(range(7), names, fontsize=9)
right.invert_yaxis()
right.set_title("Fresh starts at 28 mm", loc="left", weight="bold")
right.set_xlabel("Strict success (%)")
right.set_xlim(0, max(y) + 15)
for i, q in enumerate(y):
    right.text(q + 1, i, f"{q:.1f}", va="center", fontsize=9)
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(d / "prior.png", dpi=180)
