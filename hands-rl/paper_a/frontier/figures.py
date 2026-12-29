"""Build the review index and manuscript figures from the saved tables."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from inference import write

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
        best = json.loads(Path("lock.json").read_text())["winner"]
        ax.scatter([best], [y[best - 1]], color=colors[0], s=55, zorder=4)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Reviewed fit")
        ax.set_title(label)
        if k == "tail":
            ax.axhline(15, color=colors[0], ls=":")
    save(f, "choices")


def chart():
    a = read("outcomes.csv")
    kinds = ["old", "fixed", "marginal", "sign", "joint"]
    labels = ["Legacy", "Fixed + paired", "Menu", "Menu + sign", "Joint"]
    z = read("decisions.csv")
    values = [
        sum(float(x["q"]) > 0 for x in z if x["screen"] == k and x["batches"] == "64")
        for k in kinds
    ]
    f, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for panel, y, name in zip(
        ax,
        [
            values,
            [
                float(
                    next(
                        r["saved"] for r in a if r["scope"] == "all" and r["model"] == k
                    )
                )
                for k in kinds
            ],
        ],
        ["Eligible groups / 40", "Expected readings saved (%)"],
        strict=True,
    ):
        panel.barh(labels, y, color=[colors[1]] * 4 + [colors[2]])
        for j, v in enumerate(y):
            panel.text(v + 0.02 * max(y), j, f"{v:.3g}", va="center")
        panel.set_xlim(0, max(y) * 1.25 + 0.01)
        panel.invert_yaxis()
        panel.set_title(name)
    save(f, "coverage")
    f, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, k, label in zip(
        axes,
        ["gain", "success", "saved"],
        ["Net points", "Success difference (pp)", "Read savings (%)"],
        strict=True,
    ):
        for m, name, c in zip(
            ["flex", "suppress", "single"],
            ["Flexible", "Suppress repeat", "Train with cap"],
            colors,
            strict=True,
        ):
            vals = [
                next(r for r in a if r["scope"] == family + "_8" and r["model"] == m)
                for family in ["ppo", "a2c", "trpo", "sac", "td3"]
            ]
            y = np.array([float(v[k]) for v in vals])
            err = np.array([float(v[k + "_hi"]) for v in vals]) - y
            ax.errorbar(
                np.arange(5) + (colors.index(c) - 1) * 0.17,
                y,
                yerr=err,
                fmt="o",
                capsize=2,
                color=c,
                label=name,
                ms=4,
            )
        ax.axhline(0, color="grey", ls=":")
        ax.set_xticks(range(5), ["PPO", "A2C", "TRPO", "SAC", "TD3"], rotation=28)
        ax.set_title(label)
    axes[0].legend(fontsize=7, frameon=False)
    save(f, "transfer")


def contact():
    rows = []
    for panel in ("pilot", "hand", "stroke", "hold", "early"):
        records = [
            json.loads(s) for s in (R / f"{panel}.jsonl").read_text().splitlines()
        ]

        def key(r):
            return (
                r["mode_id"],
                r["alpha"],
                r["cut"],
                r.get("stroke", 0),
                r.get("pinch", 1),
            )

        keys = sorted({key(r) for r in records})
        cases = sorted({(r["seed"], r["i"], r["j"]) for r in records})
        for group in keys:
            batch = sorted(
                (r for r in records if key(r) == group),
                key=lambda r: (r["seed"], r["i"], r["j"]),
            )
            assert [(r["seed"], r["i"], r["j"]) for r in batch] == cases

            def array(k, batch=batch):
                return np.array([r[k] for r in batch])

            row = {
                "panel": panel,
                "mode": group[0],
                "alpha": group[1],
                "cut": group[2],
                "stroke": group[3],
                "pinch": group[4],
                "n": len(batch),
                "success": array("ok").sum(),
                "over": (array("peak") >= 6).sum(),
                "max_force": array("peak").max(),
                "full": (array("steps") == 4060).sum(),
                "support": array("sustain").mean(),
                "median_support": np.median(array("sustain")),
                "spin": array("spin").mean(),
                "best": array("spin").max(),
                "pre_spin": array("pre_spin").mean(),
                "edits": array("changes").mean(),
                "pairs": (array("min_pairs") >= 2).sum(),
            }
            rows.append(row)
    write("hand.csv", rows)
    data = [r for r in rows if r["panel"] == "hold"]
    f, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, k, title in zip(
        axes,
        ["support", "over", "spin"],
        ["Mean support (steps)", "Force violations / 72", "Mean final spin (deg)"],
        strict=True,
    ):
        x = np.arange(4)
        y = np.array([r[k] for r in data])
        ax.bar(x, y, color=[colors[0], colors[1], colors[2], "#63778c"])
        ax.set_xticks(x, ["Original", "Limit", "Support", "Stroke"], rotation=24)
        ax.set_title(title)
        for i, v in enumerate(y):
            ax.text(
                i,
                v + max(y) * 0.02,
                f"{v:.1f}" if k != "over" else str(int(v)),
                ha="center",
                fontsize=9,
            )
        ax.set_ylim(0, max(y) * 1.2 + 1)
    save(f, "hand")


def power():
    z = read("power.csv")
    f, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    for ax, rho in zip(axes, [0.001, 0.01], strict=True):
        a = [v for v in z if int(v["n"]) == 200000 and float(v["discordance"]) == rho]
        for k, c, label in zip(
            ["matched", "legacy", "joint"],
            colors,
            ["Marginal, matched", "Legacy", "Paired union"],
            strict=True,
        ):
            ax.plot(
                [float(v["rescue_share"]) for v in a],
                [100 * float(v[k]) for v in a],
                "-o",
                color=c,
                ms=4,
                label=label,
            )
        ax.set_title(f"Discordance {100 * rho:g}%")
        ax.set_xlabel("Rescue share among discordances")
        ax.set_ylabel("Acceptance probability (%)")
        ax.set_ylim(-4, 104)
    axes[0].legend(frameon=False, fontsize=8)
    save(f, "power")


if __name__ == "__main__":
    power()
    reviews()
    contact()
    chart()
