from pathlib import Path
import matplotlib.pyplot as plt
import json, numpy as np

z = json.loads(Path("r01/sac.json").read_text())
i, v = zip(*z["trace"])
fees = np.asarray(v).reshape(-1, 4, 2, 20, 3)[:, :, :, :, 2].mean(3)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.15), sharey=True)
for j, ax in enumerate(axes):
    for k, (name, c) in enumerate(
        zip(
            ["SAC", "Actor penalty", "Prior", "Both"],
            ["#475569", "#11826b", "#be5725", "#2557ae"],
        )
    ):
        ax.plot(
            np.array(i) * 4096 / 1000,
            fees[:, k, j],
            color=c,
            label=name,
            marker=".",
            lw=2,
        )
    ax.set_title("Learning rate " + ["0.0007", "0.002"][j])
    ax.set_xlabel("Transitions before batch (thousands)")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["right", "top"]].set_visible(False)
axes[0].set_ylabel("Training fees per episode")
fig.legend(
    *axes[1].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False
)
fig.tight_layout(rect=(0, 0.11, 1, 1))
fig.savefig("../priorfees.png", dpi=170)
