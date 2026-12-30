import csv
import numpy as np
import matplotlib.pyplot as plt

fig, axs = plt.subplots(1, 2, figsize=(10, 3.55), layout="constrained")
a = list(csv.DictReader(open("decisions.csv")))
for i, c in enumerate(["#93a9bc", "#007b79"]):
    ax = axs[0]
    vals = [
        sum(
            float(v["q"]) > 0
            for v in a
            if v["test"] == "joint" and v["menu"] == str(i) and v["family"] == k
        )
        for k in ("ppo", "a2c", "trpo", "sac", "td3")
    ]
    ax.bar(
        np.arange(5) + 0.36 * (i - 0.5),
        vals,
        width=0.36,
        color=c,
        label=["Previous", "With feedback"][i],
    )
ax.set_xticks(range(5), ["PPO", "A2C", "TRPO", "SAC", "TD3"])
ax.set_yticks(range(0, 9, 2))
ax.legend(frameon=False, loc="upper left")
ax.set_title(
    "A   Qualified cells per family (of 8)", loc="left", weight="bold", fontsize=12
)
ax = axs[1]
a = list(csv.DictReader(open("solver.csv")))
for j, c in enumerate(["#b75629", "#007b79", "#526885"]):
    r = [
        v
        for v in a
        if v["base"] == "0" and v["variant"] == str(j + 1) and v["metric"] == "score"
    ]
    x, l, h = np.array([[float(v[k]) for v in r] for k in ("mean", "lo", "hi")])
    ax.errorbar(
        x,
        np.arange(3)[::-1] + (1 - j) * 0.18,
        xerr=[x - l, h - x],
        fmt="o",
        color=c,
        label=["Cross", "Same fold", "Pooled"][j],
        capsize=3,
    )
ax.set_yticks(range(3), ["TRPO", "A2C", "PPO"])
ax.axvline(0, color="#78909c", lw=0.8)
ax.legend(frameon=False, loc="lower right")
ax.set_title(
    "B   Score gain over Adam (95% CI)", loc="left", weight="bold", fontsize=12
)
for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.15)
fig.savefig("comparison.png", dpi=180)
