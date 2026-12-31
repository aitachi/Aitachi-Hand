import matplotlib.pyplot as plt
import numpy as np, json
from pathlib import Path

r = json.loads(Path("r20/stats.json").read_text())
a = np.array([[v[0] for v in row["tasks"].values()] for row in r.values()])
fig, ax = plt.subplots(figsize=(9.3, 2.6))
ax.imshow(a, cmap="RdBu", vmin=-0.22, vmax=0.22, aspect="auto")
ax.set_xticks(
    range(7), ["Source", "Shock", "Degraded", "Reverse", "Lag 1", "Inertia", "Stock"]
)
ax.set_yticks(range(3), [k.upper() for k in r])
for (i, j), v in np.ndenumerate(a):
    ax.text(
        j,
        i,
        f"{v:+.4f}",
        ha="center",
        va="center",
        color="white" if v > 0.12 else "#132b38",
    )
ax.axvline(4.5, color="black", ls="--")
ax.set_title(
    "Net return change vs matched neural baseline    /    30 pairs per row",
    loc="left",
    pad=10,
)
fig.tight_layout()
fig.savefig("../effort.png", dpi=165)
