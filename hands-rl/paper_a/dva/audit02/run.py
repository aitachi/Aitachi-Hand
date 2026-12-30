"""Run from dva with python audit02/run.py."""

import sys, csv
from pathlib import Path
import numpy as np
import torch as t
from scipy.stats import t as student

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from domain import M, simulate


def sample(i, split):
    n = (128, 1024)[split]
    k = 16 * i + split
    rng = np.random.default_rng(49100000 + k)
    bank = (t.arange(6, 9).repeat(3), t.arange(3).repeat_interleave(3), M)
    z = simulate(bank, n, 48100000 + k, 0.35, 0, False, 1.22, 2, 0.004, 0.75)
    skip, late = z["y"][:, 1:4:2].cpu().numpy().astype(float).T
    q = z["forecast"][:, 0].cpu().numpy().astype(float)
    y = 100 * (late - skip) - 1
    assert np.isfinite(y).all() and len(q) == 9 * n
    assert np.allclose(y, 100 * (late - 0.01) - 100 * skip)
    u, v = rng.random((2, len(q)))
    return [(np.where(u < r, q, v), y) for r in np.linspace(0, 1, 5)]


def choose(w, y):
    g = y[w > 0.75]
    mean = g.mean()
    se = g.std(ddof=1) / np.sqrt(len(g))
    x = w - w.mean()
    pred = y.mean() + (0.875 - w.mean()) * (x @ y) / (x @ x)
    assert np.isclose(pred, np.polyval(np.polyfit(w, y, 1), 0.875))
    return [len(g), mean, se, pred], np.array(
        [False, True, mean > 0, mean > 1.645 * se, pred > 0], int
    )


def save(name, head, rows):
    with (out / name).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(head.split())
        writer.writerows(rows)


rows = []
for i in range(128):
    rules = [choose(*pair) for pair in sample(i, 0)]
    for j, (w, y) in enumerate(sample(i, 1)):
        stats, a = rules[j]
        high = w > 0.75
        v = np.mean(high * y)
        assert np.isclose(v, high.mean() * y[high].mean())
        rows.append([i, j / 4, *stats, high.sum(), y[high].mean(), *a, *(v * a)])
save(
    "blocks.csv",
    "block r calibration_high mean se prediction test_high test_mean skip fixed greedy guard linear v_skip v_fixed v_greedy v_guard v_linear",
    rows,
)
x = np.array(rows).reshape(128, 5, -1)
assert np.isfinite(x).all() and np.all(x[:, :, 11] <= x[:, :, 10])
save(
    "summary.csv",
    "r high_rate high_mean fixed greedy guard linear accept_greedy accept_guard accept_linear",
    [
        [
            j / 4,
            z[:, 6].mean() / 9216,
            z[:, 7].mean(),
            *z[:, -4:].mean(0),
            *z[:, 10:13].mean(0),
        ]
        for j, z in enumerate(x.transpose(1, 0, 2))
    ],
)
v = x[:, :, -5:].mean(1)
tests = []
for j, name in [(2, "greedy"), (3, "guard"), (1, "fixed")]:
    d = v[:, 4] - v[:, j]
    radius = student.ppf(1 - 0.05 / 6, 127) * d.std(ddof=1) / np.sqrt(128)
    tests.append(
        [
            name,
            v[:, 4].mean(),
            v[:, j].mean(),
            d.mean(),
            d.mean() - radius,
            d.mean() + radius,
            int((d > 0).sum()),
            int((d == 0).sum()),
        ]
    )
save("tests.csv", "reference linear baseline difference lower upper wins ties", tests)
