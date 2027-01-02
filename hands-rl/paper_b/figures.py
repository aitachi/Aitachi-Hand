"""Original figures from committed summary tables, no external artwork."""

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.labelcolor": "#162f45",
        "text.color": "#162f45",
        "axes.titleweight": "bold",
        "axes.edgecolor": "#b8ced3",
        "xtick.color": "#36546b",
        "ytick.color": "#36546b",
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    }
)
teal = "#007e7e"
orange = "#bc4d23"
blue = "#28518d"


def export(name):
    plt.savefig(name + ".png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()


def forest(ax, df, labels, title, mul=1000):
    y = np.arange(len(labels))
    ax.axvline(0, color="#8ca2af", lw=1)
    for j, x in enumerate(df.itertuples()):
        c = orange if x.hi < 0 else teal if x.lo > 0 else blue
        ax.plot([x.lo * mul, x.hi * mul], [j, j], color=c, lw=2)
        ax.plot(x.delta * mul, j, "o", color=c, ms=6)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.grid(True, axis="x", alpha=0.2)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_title(title, loc="left", pad=10)
    ax.set_xlabel("Change in mean reward per step  × 1,000")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, name, title in zip(
        axes, ["test", "shift"], ["Original dynamics", "Changed dynamics, retrained"]
    ):
        d = pd.read_csv(name + "/summary.csv")
        d = pd.concat([d.iloc[:-1].sort_values(["task", "algo"]), d.tail(1)])
        forest(
            ax,
            d,
            [
                f"{k.title()} / {g.upper()}" if k != "all" else "Overall"
                for k, g in zip(d.task, d.algo)
            ],
            title,
        )
    export("effects")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    d = (
        pd.read_csv("decision.csv")
        .set_index("rule")
        .loc[["mse_min", "var_min", "locked_dynamic", "split_return"]]
    )
    forest(
        axes[0],
        d,
        ["Lowest MSE", "Lowest variance", "Tuned dynamic", "Simulated return"],
        "One update vs fixed",
    )
    d = pd.read_csv("probes/summary.csv").head(4)
    forest(
        axes[1],
        d,
        ["Early", "Guarded", "Late", "Step size"],
        "End of training vs longer fixed",
    )
    export("probes")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
    for ax, name in zip(axes, ["pendulum", "cart", "servo"]):
        d = pd.read_csv(f"test/{name}_curve.csv").merge(
            pd.read_csv("locked.csv"), on=["task", "algo"]
        )
        for label, color in [("fixed", blue), ("dynamic", teal)]:
            r = d[d.arm == d[label]].groupby(["updates", "seed"]).train.mean().unstack()
            ax.plot(
                r.index,
                r.mean(1),
                label=label.title(),
                lw=2,
                color=color,
                ls="--" if label == "dynamic" else "-",
            )
            ax.fill_between(
                r.index,
                r.mean(1) - r.sem(1),
                r.mean(1) + r.sem(1),
                color=color,
                alpha=0.17,
            )
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(name.title(), loc="left")
        ax.set_xlabel("Update")
    axes[0].set_ylabel("Training reward per step")
    axes[0].legend(frameon=False)
    export("learning")
    df = pd.read_csv("fork.csv")
    keys = ["task", "algo", "seed", "update"]
    g = df[df.arm == "mse"].set_index(keys)
    h = df[df.arm == "score"].set_index(keys)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
    for ax, name in zip(axes, ["pendulum", "cart", "servo"]):
        a = g.loc[name]
        b = h.loc[name]
        diff = (a.evaluation - b.evaluation) * 1000
        x = 100 * (a.mse / b.mse - 1)
        ax.axhline(0, c="#9aafbe")
        ax.axvline(0, c="#9aafbe")
        ax.scatter(
            x,
            diff,
            s=8,
            c=np.where(diff < 0, orange, teal),
            alpha=0.52,
            edgecolors="none",
        )
        ax.set_yscale("symlog", linthresh=0.05)
        ax.set_title(name.title(), loc="left")
        ax.set_xlabel("Relative MSE change (%)")
    axes[0].set_ylabel("Reward difference × 1,000")
    export("mismatch")


if __name__ == "__main__":
    main()
