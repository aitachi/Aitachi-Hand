"""Paired seed-level contrasts. Never pool training panels or treat resets as seeds."""

import csv
from itertools import product
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
tasks = ["nav", "grasp", "graspseq", "hopper", "walker"]


def compare(name, seeds):
    with (D / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["task"], int(r["seed"]), float(r["budget"])): r for r in rows}
    assert len(data) == len(rows) == len(seeds) * 10
    for limit in (0.01, 0.001):
        print(
            limit,
            [
                sum(int(float(r[k])) for (_, _, b), r in data.items() if b == limit)
                for k in ("updates", "backtracks", "rejects")
            ],
        )
    out = [
        [
            "arm",
            "task",
            "default",
            "tight",
            "delta_pp",
            *[f"s{s}" for s in seeds],
            "loo_min",
            "loo_max",
            "two_sided_flip",
        ]
    ]
    for arm in ("native", "prior", "reversed_prior"):
        y = np.array(
            [
                [[float(data[t, s, b][arm]) for b in (0.01, 0.001)] for s in seeds]
                for t in tasks
            ]
        )
        for task, z in zip([*tasks, "macro"], [*y, y.mean(0)]):
            diff = z[:, 1] - z[:, 0]
            loo = (diff.sum() - diff) / (len(diff) - 1)
            flips = np.array(list(product((-1, 1), repeat=len(seeds)))) @ diff
            p = np.mean(np.abs(flips) >= abs(diff.sum()) - 1e-10)
            out.append(
                [arm, task, *z.mean(0), diff.mean(), *diff, loo.min(), loo.max(), p]
            )
            if arm == "native" or task == "macro":
                print(task, arm, np.round(out[-1][2:], 3))
    with (D / (name + "_pairs.csv")).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(out)


compare("low121", range(1911, 1914))
if (D / "hold137.csv").exists():
    compare("hold137", range(2011, 2017))
