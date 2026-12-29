"""Exhibits use only archived scores."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def data(file):
    with open(file + ".csv") as f:
        return list(csv.DictReader(f))


def col(a, k):
    return np.array([100 * float(r[k]) for r in a])


jade, brick, navy = "#00766e", "#b54527", "#153953"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
    }
)


def finish(f, name):
    for a in f.axes:
        a.set_axisbelow(True)
    f.tight_layout()
    f.savefig(name + ".png", dpi=190)
    plt.close(f)


def forest():
    f, axes = plt.subplots(1, 2, figsize=(9, 3.65))
    rows = data("outcomes")
    for ax, g, title in zip(
        axes,
        ["test", "rail1"],
        ["Three unseen force laws", "MuJoCo slider with blocks"],
        strict=True,
    ):
        a = [
            r
            for r in rows
            if r["panel"] == g
            and r["group"] in ["all", "ppo", "trpo", "sac", "td3", "a2c"]
        ]
        for j, r in enumerate(a):
            m, l, h = [
                float(r[k]) * 100 for k in ["d_expiry", "lo_expiry", "hi_expiry"]
            ]
            ax.errorbar(
                m,
                -j,
                xerr=[[m - l], [h - m]],
                fmt="o",
                capsize=3,
                color=jade if l > 0 else brick if h < 0 else navy,
            )
        ax.set_yticks(-np.arange(len(a)), [r["group"].upper() for r in a])
        ax.axvline(0, color=navy, lw=1)
        ax.grid(axis="x", alpha=0.16)
        ax.set_title(title, pad=12)
        ax.set_xlabel("Net score minus buying all usable packets")
        ax.set_ylim(-5.6, 0.6)
    finish(f, "transfer")


def bias():
    f, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    rows = data("calibration")
    for ax, subset, title in zip(
        axes,
        ["all", "skipped"],
        ["All eligible packets", "Packets skipped by the frozen gate"],
        strict=True,
    ):
        for j, (key, label, color) in enumerate(
            [
                ("a147", "Previous", navy),
                ("raw", "Raw", brick),
                ("calibrated", "Calibrated", jade),
            ]
        ):
            a = [
                r
                for r in rows
                if r["panel"] == "test"
                and r["subset"] == subset
                and r["group"] in ["all", "contact", "switch11", "switch18"]
                and r["model"] == key
            ]
            x = np.arange(len(a)) + (j - 1) * 0.24
            lo, m, hi = [col(a, k) for k in ["lo", "seed_bias", "hi"]]
            ax.bar(x, m, width=0.23, color=color, label=label)
            ax.errorbar(
                x, m, yerr=[m - lo, hi - m], color=navy, fmt="none", lw=1, capsize=2
            )
        ax.set_xticks(range(4), ["All", "Early", "Late", "Contact"])
        ax.set_title(title, pad=12)
        ax.set_ylabel("Actual minus predicted gain (points)")
        ax.set_ylim(-0.7, 5.6)
        ax.axhline(0, lw=0.8, color=navy)
        ax.legend(loc="upper left", ncol=3, fontsize=8, frameon=False)
        ax.grid(axis="y", alpha=0.18)
    finish(f, "bias")


def progress():
    f, axes = plt.subplots(2, 1, figsize=(9, 4.3), sharex=True)
    d = data("rounds")
    x = np.arange(1, 21)
    axes[0].bar(x, col(d, "diff"), color=[jade if i == 20 else navy for i in x])
    axes[0].set_ylabel("Net gain (points)")
    axes[0].set_title("Separate fits on the same development panel")
    axes[1].plot(x, col(d, "buy"), "o-", color=brick)
    axes[1].set_ylabel("Buy rate (%)")
    axes[1].set_xticks(x)
    axes[1].set_xlabel("Reviewed design")
    for a in axes:
        a.grid(axis="y", alpha=0.2)
    finish(f, "rounds")


def matrix():
    a = data("outcomes")
    methods = ["ppo", "a2c", "trpo", "sac", "td3"]
    z = np.array(
        [
            [
                float(
                    next(
                        r
                        for r in a
                        if r["panel"] == "test" and r["group"] == m + str(k)
                    )["d_expiry"]
                )
                * 100
                for k in (6, 7, 8)
            ]
            for m in methods
        ]
    )
    f, axes = plt.subplots(1, 2, figsize=(9, 3.65))
    ax = axes[0]
    ax.imshow(z, aspect="auto", cmap="BrBG", vmin=-1.2, vmax=1.2)
    ax.set_xticks(range(3), ["Hard stop", "Asymmetric", "Payload"])
    ax.set_yticks(range(5), [m.upper() for m in methods])
    for i, j in np.ndindex(z.shape):
        ax.text(
            j,
            i,
            f"{z[i, j]:+.3f}",
            ha="center",
            va="center",
            color="white" if abs(z[i, j]) > 0.64 else navy,
        )
    ax.set_title("Net change (points)")
    ax = axes[1]
    for g, label, color in [("test", "Unseen", navy), ("rail1", "Blocked rail", jade)]:
        r = [x for x in data("costs") if x["panel"] == g]
        ax.plot(col(r, "cost"), col(r, "difference"), "o-", color=color, label=label)
        ax.fill_between(
            col(r, "cost"), col(r, "lo"), col(r, "hi"), alpha=0.14, color=color
        )
    ax.axhline(0, color=navy, lw=0.8)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlabel("Packet price (points)")
    ax.set_title("Price sensitivity vs full purchase")
    ax.grid(axis="y", alpha=0.18)
    finish(f, "price")


if __name__ == "__main__":
    progress()
    forest()
    bias()
    matrix()
