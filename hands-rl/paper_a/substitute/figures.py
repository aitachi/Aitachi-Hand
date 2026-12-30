import matplotlib.pyplot as plt
import numpy as np, csv
from pathlib import Path


def read(f):
    return list(csv.DictReader(open(f + ".csv")))


rows = read("grid")
tasks = ["nav", "hopper", "grasp", "graspseq", "walker"]
algos = list(dict.fromkeys(r["algo"] for r in rows))
fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
x = np.array(
    [
        [
            next(float(r["success"]) for r in rows if r["task"] == t and r["algo"] == a)
            for t in tasks
        ]
        for a in algos
    ]
)
ax.imshow(x, cmap="Blues", aspect="auto", vmin=0, vmax=1)
ax.set_yticks(range(len(algos)), [s.replace("align_", "branch / ") for s in algos])
ax.set_xticks(range(5), tasks)
ax.xaxis.tick_top()
for (i, j), v in np.ndenumerate(x):
    ax.text(
        j,
        i,
        f"{v:.1%}",
        ha="center",
        va="center",
        color="white" if v > 0.57 else "#15354c",
        size=9,
    )
ax.axhline(18.5, color="#e89441", lw=2)
ax.set_title(
    "Native tasks   /   clean episode success   /   seed 154", weight="bold", pad=15
)
fig.savefig("grid.png", dpi=150)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for a in ["adaptive", "ridge", "adam", "fixed"]:
    y = [float(r["reward"]) for r in read("learning") if r["arm"] == a]
    ax[0].plot(range(1, 97), y, label=a)
ax[0].legend(frameon=False, ncol=2)
ax[0].set_title("Mean training reward per step")
ax[0].set_xlabel("Update")
r = [u for u in read("contrast") if u["family"] == "all" and u["metric"] == "score"][
    ::-1
]
v, l, h = np.array([[float(u[k]) for u in r] for k in ["mean", "lo", "hi"]])
ax[1].errorbar(
    v, np.arange(len(v)), xerr=[v - l, h - v], fmt="o", capsize=4, color="#007870"
)
ax[1].set_yticks(np.arange(len(v)), [u["comparator"] for u in r])
ax[1].axvline(0, lw=1, color="#889999")
ax[1].set_title("Adaptive minus comparator, score points")
for a in ax:
    a.spines[["right", "top"]].set_visible(False)
fig.savefig("curves.png", dpi=165)
