import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent
fig, axes = plt.subplots(
    1, 2, figsize=(10, 3.55), width_ratios=[1, 1.36], layout="constrained"
)
x = axes[0]
x.set_title("A    Fixed ORCA mount", loc="left", weight="bold")
r = json.loads((D / "../../geometry/window.json").read_text())
a = np.array([[item[0] for item in v] for _, _, rs in r for _, _, v in rs])
diff = a[:, 1] - a[:, 2]
groups = np.array([i for _, _, rs in r for (i, j, k), _, v in rs])
ds = np.unique(groups)
v = np.array([diff[groups == d].mean() * 100 for d in ds])
x.bar(ds, v, color=["#107469" if i > 0 else "#b85638" for i in v])
x.set_ylabel("Early minus late (percentage points)")
x.set_xlabel("Diameter (mm)")
x.set_xticks(ds)
x.axhline(0, color="#334654", lw=0.8)
x.set_ylim(-2, 13.5)
for d, y in zip(ds, v):
    x.text(d, y + 0.35 if y >= 0 else y - 0.8, f"{y:.1f}", ha="center", fontsize=9)
x = axes[1]
x.set_title("B    Full-budget PPO", loc="left", weight="bold")
raw = list(csv.DictReader((D / "rates.csv").open()))
for i, (k, name, col) in enumerate(
    [
        ("native", "Original", "#263854"),
        ("scaled", "Scaled, no shock", "#b85638"),
        ("none", "Scaled, shock", "#107469"),
    ]
):
    values = [
        np.mean(
            [
                float(r[k])
                for r in raw
                if r["method"] == "ppo" and r["panel"] == "full" and r["task"] == t
            ]
        )
        for t in ("nav", "hopper", "grasp", "graspseq", "walker")
    ]
    x.bar(np.arange(5) + (i - 1) * 0.24, values, width=0.235, label=name, color=col)
x.set_xticks(range(5), ["Nav", "Hopper", "Grasp", "Cycle", "Walker"])
x.set_ylim(0, 121)
x.set_yticks(range(0, 101, 20))
x.set_ylabel("Success (%)")
x.legend(loc="upper center", ncol=3, frameon=False, fontsize=8)
for x in axes:
    x.spines[["top", "right"]].set_visible(False)
    x.grid(axis="y", alpha=0.16)
    x.set_axisbelow(True)
fig.savefig(D / "stage.png", dpi=180)
