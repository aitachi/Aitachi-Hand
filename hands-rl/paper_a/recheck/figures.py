"""Tables, round links and publication figures. No training."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from results import NAMES, R, write


def data(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def col(a, k):
    return np.array([float(r[k]) * 100 for r in a])


navy, teal, rust, gray = "#16354c", "#00766e", "#b3502e", "#7895aa"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
    }
)


def end(f, name):
    for ax in f.axes:
        ax.grid(axis="y", alpha=0.12)
        ax.set_axisbelow(True)
    f.tight_layout()
    f.savefig(name + ".png", dpi=180)
    plt.close(f)


a = data("rounds")
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 4))
for k, ax, label in zip(
    ["net", "tail"], axes, ["Net change", "Worst 5% loss"], strict=True
):
    ax.bar(
        range(1, 21),
        col(a, k),
        color=[
            teal if r["i"] == "11" else navy if r["eligible"] == "True" else rust
            for r in a
        ],
    )
    ax.set_ylabel(label)
axes[0].set_title("Development panel   /   green marks the frozen policy")
axes[1].set_xticks(range(1, 21))
end(fig, "development")
s = [
    "# 逐轮训练与复审",
    "每个编号对应一次独立测量策略训练，复审后再启动下一次。使用不同冻结运动控制器和新的仿真初态，共享验证面板。损失列为最差 5% 的平均效用损失，不是训练中的固定约束。",
    "![开发期](development.png)",
    "|复审|净分差|成功率差 pp|每百回合读数|尾损|GPU %|",
    "|---|---:|---:|---:|---:|---:|",
]
for r in a:
    j = r["i"]
    s.append(
        f"|[{j}](runs/review{j}.md)|"
        + "|".join(f"{float(r[k]) * 100:.3f}" for k in ("net", "succ", "reads", "tail"))
        + f"|{float(r['gpu_pct']):.1f}|"
    )
Path("reviews.md").write_text(
    "\n\n".join(s[:3]) + "\n\n" + "\n".join(s[3:]) + "\n", encoding="utf8", newline="\n"
)
a = [
    r
    for r in data("outcomes")
    if r["panel"] == "shock"
    and r["model"] == "screened"
    and r["group"] in ["all", *NAMES]
]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
for ax, k, title in zip(
    axes,
    ["success", "reads"],
    ["Success change (percentage points)", "Readings per 100 episodes"],
    strict=True,
):
    v, lo, hi = [col(a, k + h) for h in ("", "_lo", "_hi")]
    ax.axvline(100 if k == "reads" else 0, c=gray, lw=1)
    ax.errorbar(v, -np.arange(6), xerr=[v - lo, hi - v], fmt="o", color=teal, capsize=3)
    ax.set_title(title)
    ax.set_yticks(-np.arange(6), [r["group"].upper() for r in a])
end(fig, "main")
a = data("calibration")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for j, ax in enumerate(axes):
    sub = a[j::2]
    for k, v in enumerate(sub):
        l, u = 100 * float(v["lower"]), 100 * float(v["upper"])
        ax.plot([l, u], [-k] * 2, color=teal if l >= u else rust, lw=2)
        ax.scatter(u, -k, c=rust, marker="x", label="Loss upper" if not k else None)
        ax.scatter(
            l,
            -k,
            edgecolors=navy,
            facecolors="none",
            label="Rescue lower" if not k else None,
        )
    ax.set_xscale("log")
    ax.set_yticks(-np.arange(5), [m.upper() for m in NAMES])
    ax.set_title(["Low load", "Load above threshold"][j])
    ax.set_ylim(-5.15, 0.5)
    ax.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
    ax.set_xlabel("Event probability (%) on a log scale")
end(fig, "bounds")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for j, label in enumerate(["Unchanged bias", "Late shock includes bias"]):
    sub = [
        r
        for r in data("external")
        if r["panel"].startswith(f"lag{j}_") and r["group"] == "all"
    ]
    for ax, k, title in zip(
        axes,
        ["gain", "success"],
        ["Net change (points)", "Success change (pp)"],
        strict=True,
    ):
        ax.plot([0, 4, 8, 12], col(sub, k), "o-", label=label, color=[navy, teal][j])
        ax.fill_between(
            [0, 4, 8, 12],
            col(sub, k + "_lo"),
            col(sub, k + "_hi"),
            alpha=0.13,
            color=[navy, teal][j],
        )
        ax.set_title(title)
        ax.set_xticks([0, 4, 8, 12])
        ax.set_xlabel("Delivery delay (actions)")
        ax.axhline(0, c=gray, lw=0.7)
axes[0].legend(fontsize=8, frameon=False)
end(fig, "delays")
records = []
for name in [
    "pilot",
    "close",
    "drift",
    "brake",
    "track",
    "hex_check",
    "center",
    "transfer",
    "omission",
]:
    items = [
        json.loads(line) for line in (R / (name + ".jsonl")).read_text().splitlines()
    ]
    for key in sorted({(r["shape"], r.get("variant", "prior")) for r in items}):
        b = [r for r in items if (r["shape"], r.get("variant", "prior")) == key]
        records.append(
            {
                "panel": name,
                "shape": key[0],
                "variant": key[1],
                "n": len(b),
                "passed": sum(r["ok"] for r in b),
                "full": sum(r["steps"] == 4060 for r in b),
                "support": sum(r["min_pairs"] >= 2 for r in b),
                "force": sum(r["peak"] >= 6 for r in b),
                "best": max(r["spin"] for r in b),
                "median": np.median([r["spin"] for r in b]),
            }
        )
write("mechanics.csv", records)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.65))
for ax, s in zip(axes, ["mild", "oval"], strict=True):
    for j, k in enumerate(["base", "geometry", "active"]):
        row = next(
            x
            for x in records
            if x["panel"] == "transfer" and x["shape"] == s and x["variant"] == k
        )
        ax.bar(
            np.arange(3) + (j - 1) * 0.26,
            [row[v] for v in ["full", "support", "passed"]],
            width=0.25,
            color=[gray, navy, teal][j],
            label=["Prior path", "Geometry", "With recheck"][j],
        )
    ax.set_title({"mild": "Axis ratio 0.99", "oval": "Axis ratio 0.96"}[s])
    ax.set_xticks(range(3), ["Full length", "Support", "Strict pass"])
    ax.set_ylim(0, 39)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper center")
axes[0].set_ylabel("Trials out of 36")
end(fig, "hand")
