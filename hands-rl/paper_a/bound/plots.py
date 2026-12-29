"""Regenerate figures and the reviewed development index using repository CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def pct(rows, k):
    return np.array([float(r[k]) * 100 for r in rows])


def save(f, name):
    for ax in f.axes:
        ax.grid(axis="x", alpha=0.14)
        ax.set_axisbelow(True)
    f.tight_layout()
    f.savefig(name + ".png", dpi=180)
    plt.close(f)


green = "#00766e"
red = "#ba4b2b"
blue = "#183954"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
    }
)
r = load("rounds")
f, axes = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
for ax, k, label in zip(
    axes, ["skip", "success"], ["Skipped (%)", "Success Δ (pp)"], strict=True
):
    ax.bar(
        np.arange(1, 21),
        pct(r, k),
        color=[
            red if float(x["floor"]) < 0 else green if x["round"] == "15" else blue
            for x in r
        ],
    )
    ax.set_ylabel(label)
    ax.axhline(0, color=blue, lw=0.6)
axes[0].set_title("Development only   /   orange marks a failed family constraint")
axes[1].set_xticks(np.arange(1, 21))
save(f, "rounds")
rows = load("outcomes")
for panel in ["servo", "arm"]:
    subset = [
        r
        for r in rows
        if r["panel"] == panel
        and r["group"]
        in ["all", "ppo", "sac", "a2c", "td3", "trpo", "contact", "event18"]
    ]
    f, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, k, title in zip(
        axes,
        ["net", "success"],
        ["Net utility (points)", "Success (percentage points)"],
        strict=True,
    ):
        y = -np.arange(len(subset))
        for j, row in enumerate(subset):
            m, a, b = [100 * float(row[x]) for x in [k, k + "_lo", k + "_hi"]]
            ax.errorbar(
                m,
                -j,
                xerr=[[m - a], [b - m]],
                color=green if a > 0 else red if b < 0 else blue,
                fmt="o",
                capsize=3,
            )
        ax.set_yticks(
            y, [row["group"].upper().replace("EVENT18", "LATE") for row in subset]
        )
        ax.axvline(0, color=blue, lw=0.8)
        ax.set_title(title)
        ax.set_ylim(-7.7, 0.7)
    save(f, panel)
z = [
    x
    for x in rows
    if x["panel"] == "servo"
    and x["group"] in ("all", "ppo", "a2c", "contact", "event18")
]
f, ax = plt.subplots(figsize=(9, 3.5))
for j, (k, name, color) in enumerate(
    [
        ("pred", "Estimate", blue),
        ("upper", "Upper score", green),
        ("gain", "Observed benefit", red),
    ]
):
    ax.bar(
        np.arange(5) + (j - 1) * 0.24, pct(z, k), width=0.235, color=color, label=name
    )
ax.set_xticks(range(5), [row["group"].upper().replace("EVENT18", "LATE") for row in z])
ax.axhline(0, c=blue, lw=0.7)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
ax.set_ylabel("Points on skipped readings")
save(f, "bias")
s = [
    "# 20 轮开发复审",
    "橙色柱表示至少一项分组约束未通过。按各组净收益与成功率均不降的条件，选择节省最多的第 15 轮。以下仅为开发集结果。",
    "![开发集](rounds.png)",
    "| 复审 | 少买 % | 净分差 | 成功率差 pp | 损失 / 挽回 | 通过 |",
    "|---|---:|---:|---:|---:|---|",
]
for x in r:
    i = x["round"]
    s.append(
        f"| [{i}](runs/review{i}.md) | {float(x['skip']) * 100:.3f} | {float(x['net']) * 100:+.4f} | {float(x['success']) * 100:+.4f} | {x['harm']} / {x['rescue']} | {'是' if float(x['floor']) >= 0 else '否'} |"
    )
Path("reviews.md").write_text(
    "\n\n".join(s[:3]) + "\n\n" + "\n".join(s[3:]) + "\n", encoding="utf8", newline="\n"
)
