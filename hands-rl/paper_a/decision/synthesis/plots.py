import numpy as np, csv
import matplotlib.pyplot as p
from pathlib import Path


def table(f):
    return list(csv.DictReader(open(f)))


p.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "font.size": 10,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
    }
)
c = ["#176B70", "#C2532A", "#315DA0"]
fig, ax = p.subplots(1, 2, figsize=(9, 3.3))
rows = table("r1/screen.csv")
for i, u in enumerate((4, 12)):
    a = np.load(f"r1/eval{u}.npy")
    ax[0].plot(
        range(8), a[:7, 0, :, :, 0].mean((0, 2)), ".-", color=c[i], label=f"{u} updates"
    )
    ax[1].plot(
        [0.02, 0.05, 0.09, 0.14, 0.19, 0.25, 0.31, 0.37],
        a[7:, 0, 5, :, 2].mean(1)
        / (4 * np.array([0.02, 0.05, 0.09, 0.14, 0.19, 0.25, 0.31, 0.37])),
        ".-",
        color=c[i],
    )
ax[0].axhline(a[:7, 1, 0, :, 0].mean(), color=c[2], ls="--", label="Rule")
ax[0].set_xticks(range(8), [r["alpha"] for r in rows[:8]], rotation=40)
ax[0].set_title("Mean return vs temperature")
ax[1].set_title("Effort vs price  /  α = .04")
ax[0].legend(fontsize=8, loc="center right")
ax[1].axvspan(0.02, 0.09, color="grey", alpha=0.12)
fig.tight_layout()
fig.savefig("temperature.png", dpi=165)
fig, ax = p.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for j, task in enumerate(["pendulum", "cart"]):
    r = [a for a in table("r7/tests.csv") if a["task"] == task]
    for i, a in enumerate(r):
        lo, m, hi = [float(a[v]) for v in ["lo", "net", "hi"]]
        ax[j].plot([lo, hi], [i, i], color=c[i % 3], lw=2)
        ax[j].scatter([m], [i], c=c[i % 3], s=36)
    ax[j].set_yticks(
        range(4),
        ["T vs extended", "T vs extended (broad)", "Extension effect", "Change in gap"],
    )
    ax[j].set_title(["Pendulum", "CartPole"][j])
    ax[j].axvline(0, ls=":", c="black")
    ax[j].set_ylim(3.6, -0.6)
    ax[j].set_xlabel("Return difference")
fig.tight_layout()
fig.savefig("support.png", dpi=165)
fig, ax = p.subplots(1, 2, figsize=(9, 3.1))
for j, k in enumerate(["pendulum", "cart"]):
    for i, arm in enumerate(["time", "finite", "extended"]):
        r = [
            a
            for a in table("r7/cells.csv")
            if a["task"] == k and a["broad"] == "0" and a["arm"] == arm
        ]
        ax[j].bar(
            np.arange(4) + 0.24 * (i - 1),
            [-float(y["net"]) for y in r[:4]],
            width=0.24,
            color=c[i],
            label=["Time", "Finite", "Extended"][i],
        )
    ax[j].set_xticks(range(4), ["Nominal", "Double", "Fast", "Triple"])
    ax[j].set_title(["Pendulum loss", "CartPole loss"][j])
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig("prices.png", dpi=165)
