"""Render manuscript from locked CSVs only."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(fn):
    with open(fn + ".csv") as h:
        return list(csv.DictReader(h))


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
    }
)
jade, brick, blue = "#00756e", "#b94825", "#274460"


def done(f, name):
    for ax in f.axes:
        ax.axhline(0, lw=0.9, color=blue)
        ax.grid(axis="y", alpha=0.15)
    f.tight_layout()
    f.savefig(name + ".png", dpi=190)
    plt.close(f)


def col(data, key):
    return np.array([float(r[key]) * 100 for r in data])


def delta(a, d, x, color):
    m, l, u = [col(d, k) for k in ["delta", "lo", "hi"]]
    a.errorbar(x, m, yerr=[m - l, u - m], color=color, fmt="o-", capsize=3)


def main():
    d = rows("trajectory")
    f, ax = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    x = np.arange(1, 21)
    ax[0].bar(x, col(d, "d_always") - 0.2, color=blue)
    ax[0].set_title("Net gain over the expiry rule (points)")
    ax[1].bar(x, col(d, "d_matched"), color=jade)
    ax[1].set_title("Net gain over equal-count random requests (points)")
    ax[1].set_xticks(x)
    ax[1].set_xlabel("Reviewed development round")
    done(f, "rounds")
    f, ax = plt.subplots(1, 2, figsize=(9, 3.7))
    d = [r for r in rows("decomposition") if r["cost"] == "0.01"]
    x = np.arange(len(d))
    ax[0].bar(x - 0.18, col(d, "targeting"), 0.36, color=jade, label="Targeting")
    ax[0].bar(x + 0.18, col(d, "volume"), 0.36, color=brick, label="Volume")
    ax[0].scatter(x, col(d, "gap"), color=blue, s=25, label="Sum")
    ax[0].legend(frameon=False, ncol=3, fontsize=8)
    ax[0].set_xticks(
        x,
        ["Familiar", "New", "Arm", "Stop", "Winch", "Rail", "Blocked"],
        rotation=32,
        ha="right",
    )
    ax[0].set_title("Net gain over expiry (points)")
    ax[0].set_ylim(-0.36, 0.48)
    p = [r for r in rows("prices") if r["panel"] == "target"]
    delta(ax[1], p, col(p, "cost"), jade)
    ax[1].set_xlabel("Packet cost in points")
    ax[1].set_title("New plants vs expiry (points)")
    done(f, "mechanism")
    f, ax = plt.subplots(1, 2, figsize=(9, 3.35))
    d = [
        r
        for r in rows("summary")
        if r["panel"] == "target" and r["group"].startswith("delay")
    ]
    x = np.arange(0, 17, 4)
    for key, lab, color in [
        ("net", "Learned", jade),
        ("blind", "Stale fallback", brick),
        ("never", "Pilot only", blue),
    ]:
        ax[0].plot(x, col(d, key), "o-", color=color, label=lab)
    ax[0].set_ylim(69, 99)
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("Net tracking score")
    ax[1].plot(x, col(d, "d_expiry"), "o-", color=brick, label="vs expiry")
    ax[1].plot(x, col(d, "d_matched"), "o-", color=jade, label="vs matched")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("Incremental gain (points)")
    for a in ax:
        a.set_xticks(x)
        a.set_xlabel("Delivery delay in actions")
    done(f, "latency")


if __name__ == "__main__":
    main()
