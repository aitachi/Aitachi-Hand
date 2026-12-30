"""From dva run python audit01/run.py with CUDA."""

import csv, sys
from pathlib import Path
import numpy as np
import torch as t
from scipy.stats import t as student

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from domain import simulate, M

bank = (t.arange(6, 9).repeat(3), t.arange(3).repeat_interleave(3), M)
rows = []
for i in range(80):
    seed = 46100000 + 16 * i
    independent = np.random.default_rng(47100000 + i).random(9216)
    for shock in [0.21, 0.28, 0.35]:
        z = simulate(bank, 1024, seed, shock, 0, False, 1.22, 2, 0.004, 0.75)
        skip, late, early, both = z["y"][:, 1::2].cpu().numpy().astype(float).T
        q, jump, _ = z["forecast"].cpu().numpy().T
        assert (
            len(skip) == len(independent)
            and np.isfinite(skip + late + early + both).all()
        )
        if shock == 0.21:
            first = q.copy(), jump.copy()
        assert np.array_equal(first[0], q) and np.array_equal(first[1], jump)
        timing = 100 * (late - early)
        purchase = 100 * (late - skip) - 1
        assert np.allclose(timing, purchase - (100 * (early - skip) - 1))
        for label, w in [("latent", q), ("independent", independent)]:
            for group, m in [("all", w >= 0), ("high", w > 0.75), ("low", w < 0.25)]:
                rows.append(
                    [
                        seed,
                        shock,
                        label,
                        group,
                        m.sum(),
                        jump[m].mean(dtype=float),
                        timing[m].mean(),
                        purchase[m].mean(),
                        (purchase * m).mean(),
                    ]
                )


def save(name, header, values):
    with (root / name).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(values)


save("blocks.csv", "seed shock signal group count jump timing purchase deploy", rows)


def arr(s, l="latent", g="all"):
    a = np.array([r[4:] for r in rows if r[1:4] == [s, l, g]])
    assert a.shape == (80, 5)
    return a.T


for s in [0.21, 0.28, 0.35]:
    assert np.array_equal(arr(s), arr(s, "independent"))


def gap(l):
    return arr(0.28, l, "high")[2] - arr(0.28, l, "low")[2]


tests = [
    arr(0.21)[2],
    arr(0.28)[2],
    arr(0.28)[3],
    arr(0.35, "latent", "high")[3],
    arr(0.35, "independent", "high")[3],
    gap("latent") - gap("independent"),
]
out = []
for name, d, x in zip(
    "timing21 timing28 purchase28 high35 independent35 gap_difference28".split(),
    [-1, 1, -1, 1, -1, 1],
    tests,
):
    radius = student.ppf(1 - 0.05 / 12, 79) * x.std(ddof=1) / np.sqrt(80)
    out.append(
        [
            name,
            x.mean(),
            x.mean() - radius,
            x.mean() + radius,
            int(d * x.mean() > radius),
        ]
    )
save("tests.csv", "contrast mean lower upper passed", out)
for s in [0.28, 0.35]:
    for l in ["latent", "independent"]:
        print(s, l, arr(s, l, "high").mean(1), gap(l).mean())
