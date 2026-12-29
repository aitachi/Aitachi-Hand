"""Conditional reset intervals and paired incidence by support gate."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent


def read(name):
    with (D / f"{name}140.csv").open() as f:
        return list(csv.DictReader(f))


fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
for i, r in enumerate(r for r in read("gain") if r["rule"] != "fixed"):
    y = 5 - i
    z, l, h = [float(r[k]) for k in ["net_vs_fixed_pp", "fixed_lo", "fixed_hi"]]
    c = "#08655e" if i < 3 else "#a4431e"
    a.plot([l, h], [y, y], color=c, lw=2)
    a.scatter(z, y, c=c, s=30)
a.set_yticks(
    range(6),
    [
        "Delay / gain",
        "Delay / mismatch",
        "Delay / all",
        "Now / gain",
        "Now / mismatch",
        "Now / all",
    ],
)
a.axvline(0, color="#767676", ls="--", lw=1)
a.set(title="Reading cost = 1% of success", xlabel="Net change vs fixed prior (pp)")


def rates(name, n):
    return (
        np.array([int(r["missing_ms"]) for r in read(name)]).reshape(16, n) > 0
    ).sum(0)


x = rates("support", 5)
b.barh(np.arange(5), x, color=["#637a89", "#637a89", "#637a89", "#08655e", "#08655e"])
b.scatter(rates("thin", 3), [5] * 3, c="#a4431e", s=36)
b.set_yticks(range(6), ["No extra", "Static", "History", "Forecast", "Both", "Random"])
b.set(
    xlim=(0, 16),
    xticks=[0, 4, 8, 12, 16],
    title="Loss of two-finger support",
    xlabel="Affected cases out of 16",
)
for ax in [a, b]:
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(D / "panel140.png", dpi=180)
