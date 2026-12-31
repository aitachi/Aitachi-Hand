from pathlib import Path
import csv
import matplotlib.pyplot as p
import numpy as np

p.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "text.color": "#16344a",
        "axes.labelcolor": "#16344a",
    }
)


def get(name):
    return list(csv.DictReader((Path(__file__).parent / (name + ".csv")).open()))


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(name + ".png", dpi=170, bbox_inches="tight")
    p.close(fig)


colors = ["#00786d", "#3c62a3", "#ba5424", "#7d5586", "#646e79"]
fig, ax = p.subplots(1, 2, figsize=(10, 3.7))
data = [r for r in get("lag_summary") if r["clipped"] == "True"]
for color, key, label in zip(
    colors,
    ["forecast", "current", "deadline", "myopic", "never"],
    ["Forecast", "Current", "Deadline", "Myopic", "Never"],
):
    s = [r for r in data if r["rule"] == key]
    for a, k in zip(ax, ["net", "orders"]):
        a.plot(
            [0, 1, 3, 6],
            [float(r[k]) for r in s],
            marker="o",
            ms=4,
            lw=2 if key == "forecast" else 1.3,
            color=color,
            label=label,
        )
        a.set(xticks=[0, 1, 3, 6], xlabel="Delivery delay (actions)")
        a.grid(axis="y", alpha=0.2)
ax[0].set_title("Discounted return")
ax[1].set_title("Orders per episode")
fig.legend(
    *ax[0].get_legend_handles_labels(),
    loc="upper center",
    ncol=5,
    bbox_to_anchor=(0.5, 1.1),
    frameon=False,
)
finish(fig, "lag")
fig, ax = p.subplots(1, 2, figsize=(10, 3.1))
z = get("gate")
x = np.arange(5)
for a, key, title in zip(
    ax,
    ["vs_stale", "vs_raw"],
    ["Gate minus stale calibration", "Gate minus always recalibrating"],
):
    d = np.array([float(r[key]) for r in z])
    a.bar(x, d, width=0.64, color=np.where(d > 0, colors[0], colors[2]))
    a.axhline(0, color="#415775", lw=0.8)
    a.set(
        xticks=x,
        xticklabels=[r["scale"] for r in z],
        xlabel="Actual noise scale",
        title=title,
        ylabel="Net return difference",
    )
    a.grid(axis="y", alpha=0.18)
finish(fig, "gate")
fig, ax = p.subplots(1, 3, figsize=(10.6, 4))
z = get("tasks")
for a, key, title in zip(
    ax,
    ["menu", "budget", "direct"],
    ["Change one candidate", "Reallocate the budget", "Change direct rule"],
):
    d = np.array([float(r[key]) * 1000 for r in z])
    a.barh(range(11), d, color=np.where(d > 0, colors[0], colors[2]))
    a.axhline(8.5, color="#8f9faa", ls="--")
    a.axvline(0, color="#415775", lw=0.7)
    a.set(
        yticks=range(11),
        yticklabels=[r["task"].title() for r in z] if key == "menu" else [],
        title=title,
        xlabel="Change × 1,000",
    )
    a.invert_yaxis()
finish(fig, "menus")
