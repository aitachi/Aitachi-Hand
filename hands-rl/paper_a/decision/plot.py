from pathlib import Path
import numpy as np, csv, json
import matplotlib.pyplot as plt
from stats import read

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": "#153650",
        "axes.labelcolor": "#153650",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
    }
)


def finish(name):
    plt.tight_layout()
    plt.savefig(name + ".png", dpi=165, bbox_inches="tight")
    plt.close()


data = list(csv.DictReader(open("r01.csv")))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for axis, task in zip(axes, ["pendulum", "hopper"]):
    axis.axhline(0, c="#34577a", lw=1)
    for j, alg in enumerate(["ppo", "sac", "td3"]):
        y = np.array(
            [float(r["value"]) for r in data if r["task"] == task and r["algo"] == alg]
        ).reshape(3, 2)
        d = y[:, 1] - y[:, 0]
        axis.scatter(
            j + np.linspace(-0.11, 0.11, 3),
            d,
            c=np.where(d > 0, "#087e70", "#b85128"),
            s=35,
        )
        axis.plot([j - 0.22, j + 0.22], [d.mean()] * 2, c="#132d40", lw=2)
    axis.set(
        title=task.title(),
        xticks=range(3),
        xticklabels=["PPO", "SAC", "TD3"],
        ylabel="Return change vs standard loss",
    )
    axis.grid(axis="y", alpha=0.17)
finish("motors")


def paired(n):
    cfg, arms, y = read(n)
    ref = arms.index(cfg.get("reference", "full"))
    tgt = arms.index(cfg["target"])
    d = y[:, :, tgt, 0] - y[:, :, ref, 0]
    fig, axes = plt.subplots(1, len(d), figsize=(10, 3.0), squeeze=False)
    for ax, task, z in zip(axes[0], cfg["tasks"], d):
        ax.axhline(0, lw=1, c="#415775")
        ax.bar(
            np.arange(len(z)),
            np.sort(z),
            width=0.92,
            color=np.where(np.sort(z) > 0, "#087e70", "#b85128"),
        )
        ax.set(title=task, xlabel="Ranked seed", ylabel="Return difference")
    finish(f"paired{n}")


r = list(csv.DictReader(open("primary.csv")))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
for ax, subset, title in zip(
    axes, [r[:3], r[3:]], ["Seven development tasks", "Two new tasks"]
):
    for j, row in enumerate(subset):
        m, l, h = [float(row[k]) * 1000 for k in ["diff", "low", "high"]]
        color = "#087e70" if l > 0 else "#b85128" if h < 0 else "#3f6695"
        ax.plot([l, h], [2 - j, 2 - j], color=color, lw=2.2)
        ax.scatter([m], [2 - j], s=34, c=color)
    ax.set(
        yticks=[2, 1, 0],
        yticklabels=["MSE", "Fixed", "Hard"],
        title=title,
        ylim=(-0.5, 2.5),
        xlabel="Change in return × 1,000",
    )
    ax.axvline(0, c="#415775", lw=0.8)
    ax.grid(axis="x", alpha=0.14)
finish("primary")
r = list(csv.DictReader(open("tasks.csv")))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
for ax, k, f, title in zip(
    axes,
    ["vs_mse", "movement"],
    [1000, 100],
    ["Return change vs MSE × 1,000", "Stage weights changed (%)"],
):
    d = np.array([float(row[k]) * f for row in r])
    ax.barh(np.arange(len(r)), d, color=np.where(d >= 0, "#087e70", "#b85128"))
    ax.set(
        yticks=np.arange(len(r)),
        yticklabels=[z["task"].title() for z in r],
        title=title,
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15)
    ax.axvline(0, c="#405269", lw=0.7)
finish("tasks")
