"""Build the review index and manuscript figures from the saved tables."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bounds import write

R = Path("runs")
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#b0c2cc",
        "text.color": "#132f46",
        "xtick.color": "#324e5e",
        "ytick.color": "#324e5e",
    }
)
colors = ["#bc5338", "#295da2", "#008271"]


def read(file):
    return list(csv.DictReader(Path(file).read_text().splitlines()))


def save(f, name):
    f.tight_layout()
    f.savefig(name + ".png", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(f)


def reviews():
    lines = [
        "# 逐轮复审记录",
        "每个链接包含四档开发集统计和当时的下一步决定。净分为四档平均，尾损列为四档 CVaR 的最大值。开发集重复使用，仅用于选择。",
        "|轮次|训练初态|净分|最低成功率差 pp|最低节省 %|最高尾损|GPU %|",
        "|---|---|---|---|---|---|---|",
    ]
    rec = []
    for i in range(1, 21):
        z = json.loads((R / f"fit{i}.json").read_text())
        x = np.array(z["rows"])
        n = z["config"]["n"] * 40 * 8
        rec.append(
            {
                "i": i,
                "starts": n,
                "gain": x[:, 0].mean(),
                "success": x[:, 1].min(),
                "saved": x[:, 2].min(),
                "tail": x[:, 3].max(),
                "gpu": z["gpu"],
                "seconds": z["seconds"],
            }
        )
        r = rec[-1]
        lines.append(
            f"|[{i}](runs/review{i}.md)|{n}|{r['gain']:.4f}|{r['success']:.4f}|{r['saved']:.3f}|{r['tail']:.3f}|{r['gpu']:.1f}|"
        )
    write("rounds.csv", rec)
    Path("reviews.md").write_text(
        "\n\n".join(lines[:2] + ["\n".join(lines[2:])]) + "\n", encoding="utf8"
    )
    print(
        "starts", sum(r["starts"] for r in rec), "GPU", np.mean([r["gpu"] for r in rec])
    )
    f, axes = plt.subplots(1, 2, figsize=(9, 3.05))
    x = np.arange(1, 21)
    for ax, k, label in zip(
        axes,
        ["gain", "tail"],
        ["Mean net gain  /  points", "Largest delay-specific tail loss"],
        strict=True,
    ):
        y = [r[k] for r in rec]
        ax.plot(x, y, "o-", color=colors[1], ms=4)
        ax.scatter([10], [y[9]], color=colors[0], s=55, zorder=4)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Reviewed fit")
        ax.set_title(label)
        if k == "tail":
            ax.axhline(15, color=colors[0], ls=":")
    save(f, "choices")


def chart():
    a = read("outcomes.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.35))
    for j, (ax, k, title) in enumerate(
        zip(
            axes,
            ["gain", "success", "saved"],
            ["Net gain (points)", "Success change (pp)", "Reads saved (%)"],
            strict=True,
        )
    ):
        for n, (name, label) in enumerate(
            [("previous", "Previous"), ("raw", "Delay-aware"), ("safe", "Screened")]
        ):
            r = [
                z
                for z in a
                if z["model"] == name and z["scope"] in ("d0", "d4", "d8", "d12")
            ]
            y = np.array([float(z[k]) for z in r])
            err = np.array([float(z[k + "_hi"]) for z in r]) - y
            ax.errorbar(
                np.arange(4) * 4 + 0.15 * (n - 1),
                y,
                yerr=err,
                fmt="o-",
                ms=4,
                lw=1.8,
                capsize=3,
                label=label,
                color=colors[n],
            )
        ax.axhline(0, ls=":", color="grey")
        ax.set_xticks([0, 4, 8, 12])
        ax.set_xlabel("Delivery delay (actions)")
        ax.set_title(title)
        if not j:
            ax.legend(frameon=False, fontsize=8)
    save(fig, "time")
    mask = np.array([float(z["weight"]) for z in read("limits.csv")]).reshape(4, 2, 10)[
        :, 0
    ]
    f, ax = plt.subplots(figsize=(10, 3.3))
    ax.imshow(mask, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(
        range(10),
        [
            s + "\n" + t
            for s in ["PPO", "A2C", "TRPO", "SAC", "TD3"]
            for t in ("Low", "High")
        ],
    )
    ax.set_yticks(range(4), [0, 4, 8, 12])
    ax.set_ylabel("Delay")
    for i, j in np.ndindex(mask.shape):
        ax.text(
            j,
            i,
            f"{mask[i, j]:.2f}",
            ha="center",
            va="center",
            color="white" if mask[i, j] > 0.6 else "#143449",
        )
    ax.set_title("Probability of using the candidate after calibration")
    save(f, "cells")


def hand():
    data = [r for r in read("hand.csv") if r["panel"] == "confirm"]
    f, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, k, title in zip(
        axes,
        ["support", "spin", "over"],
        [
            "Support duration (steps)",
            "Mean final rotation (deg)",
            "Force violations / 72",
        ],
        strict=True,
    ):
        x = np.arange(5)
        y = np.array([float(z[k]) for z in data])
        ax.bar(x, y, color=[colors[1]] + 4 * [colors[2] if k != "over" else colors[0]])
        ax.set_xticks(x, ["Gap", "Soft", "Full", "Mild", "Limit"], rotation=30)
        ax.set_title(title)
        for i, v in enumerate(y):
            ax.text(
                i,
                v + max(y) * 0.02,
                f"{v:.1f}" if k != "over" else str(int(v)),
                ha="center",
                fontsize=9,
            )
        ax.set_ylim(0, max(y) * 1.2)
    save(f, "hand")


if __name__ == "__main__":
    reviews()
    hand()
    chart()
