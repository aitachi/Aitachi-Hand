"""Render the paired primary, mechanism and optimizer panels."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import METH, ROOT, TASKS


def read(file):
    with (ROOT / (file + ".csv")).open() as h:
        return list(csv.DictReader(h))


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
    }
)
colors = ["#0b746e", "#bd532f"]
labels = ["All methods", "PPO replication"]


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / (name + ".png"), dpi=190)
    plt.close(fig)


def forest():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, tag, name in zip(
        axes,
        ["", "_refined"],
        ["Source only vs DD", "With refinement vs DD"],
        strict=True,
    ):
        for j, panel in enumerate(["test", "confirm"]):
            rows = read(panel + tag + "_intervals")
            for i, key in enumerate(["all", *TASKS]):
                r = next(
                    x
                    for x in rows
                    if x["group"] == key and x["base"] == "DD" and x["metric"] == "net"
                )
                m, l, u = [float(r[k]) * 100 for k in ["delta", "lo", "hi"]]
                ax.errorbar(
                    m,
                    -i + 0.12 - 0.24 * j,
                    xerr=[[m - l], [u - m]],
                    fmt="o",
                    capsize=3,
                    color=colors[j],
                    label=labels[j] if not i else None,
                )
        ax.axvline(0, color="#7893a4", lw=1)
        ax.set_title(name, pad=14)
        ax.grid(axis="x", alpha=0.18)
        ax.set_yticks(
            -np.arange(6),
            ["Macro", "Navigation", "Hopper", "Grasp", "Grasp cycle", "Walker"],
        )
        ax.set_xlabel("Net difference (percentage points)")
        ax.set_ylim(-6.3, 0.6)
        ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=8)
    finish(fig, "effects")


def matrix():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.65))
    for ax, key, title in zip(
        axes, ["nested", "refined"], ["Source only", "Refinement"], strict=True
    ):
        rows = read("test_refined_means")

        def val(t, m, p, rows=rows):
            return float(
                next(
                    r["net"]
                    for r in rows
                    if r["group"] == t + "_" + m and r["policy"] == p
                )
            )

        a = np.array(
            [[100 * (val(t, m, key) - val(t, m, "DD")) for t in TASKS] for m in METH]
        )
        ax.imshow(a, cmap="BrBG", vmin=-4, vmax=4, aspect="auto")
        for i, j in np.ndindex(a.shape):
            ax.text(
                j,
                i,
                f"{a[i, j]:+.2f}",
                ha="center",
                va="center",
                color="white" if abs(a[i, j]) > 2.4 else "#102c43",
            )
        ax.set_xticks(range(5), ["Nav", "Hopper", "Grasp", "Cycle", "Walker"])
        ax.set_yticks(range(5), [m.upper() for m in METH])
        ax.tick_params(length=0)
        ax.set_title(title + " minus DD (pp)", pad=12)
    finish(fig, "transfer")


def curve():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    xx = np.arange(1, 21)
    a = axes[0]
    a.bar(xx, [100 * float(r["vs_DD"]) for r in read("rounds")], color=colors[1])
    a.set_title("I   Source-only development")
    a.set_ylabel("Net difference vs DD (pp)")
    b = axes[1]
    for i, p in enumerate(["test", "confirm"]):
        base = next(
            float(r["net"])
            for r in read(p + "_means")
            if r["group"] == "all" and r["policy"] == "DD"
        )
        b.plot(
            xx,
            [100 * (float(r["net"]) - base) for r in read(p + "_iterations")],
            ".-",
            color=colors[i],
            label=labels[i],
        )
    b.legend(frameon=False, fontsize=8)
    b.set_title("II   Locked candidate replay")
    for a in axes:
        a.set_xticks([1, 5, 10, 15, 20])
        a.axhline(0, lw=1, color="#7893a4")
        a.set_xlabel("Iteration")
        a.grid(axis="y", alpha=0.18)
    finish(fig, "iterations")


if __name__ == "__main__":
    forest()
    matrix()
    curve()
