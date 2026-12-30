from stats import np, csv
import matplotlib.pyplot as plt


def read(f):
    return list(csv.DictReader(open(f + ".csv")))


fig, axs = plt.subplots(1, 2, figsize=(10, 3.65), layout="constrained")
for ax, (a, b, c), title in zip(
    axs,
    [("adaptive", "fixed", "matched"), ("adaptive", "base", "fixed")],
    ["Compact motors / terminal score", "Walker PPO / success (pp)"],
):
    f = read("seeds" if ax == axs[0] else "walker")

    def get(arm):
        return np.array([float(r["score"]) for r in f if r["arm"] == arm])

    for j, (key, color) in enumerate([(b, "#037469"), (c, "#c46927")]):
        x = get(a) - get(key)
        ax.scatter(
            np.arange(len(x)) + 0.22 * j, x, s=22, color=color, label="vs " + key
        )
    ax.axhline(0, color="#486879", lw=1)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_title(title, weight="bold")
    ax.set_xlabel("Paired seed index")
    ax.spines[["right", "top"]].set_visible(False)
fig.savefig("pairs.png", dpi=180)
fig, ax = plt.subplots(figsize=(9, 3.3), layout="constrained")
for arm in ["base", "uniform", "fixed", "lambda", "gate", "adaptive"]:
    x = [float(r["score"]) for r in read("walker") if r["arm"] == arm]
    ax.scatter([arm] * len(x), x, s=25, color="#167b7a", alpha=0.5)
    ax.scatter([arm], [np.mean(x)], marker="_", s=500, color="#a3461b", linewidth=3)
ax.set_ylabel("Walker PPO success (%)")
ax.set_title("Individual seeds and means   /   20 matched starts per arm")
ax.spines[["right", "top"]].set_visible(False)
fig.savefig("walker.png", dpi=160)
