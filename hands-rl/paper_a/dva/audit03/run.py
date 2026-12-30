"""Run from dva with python audit03/run.py."""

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
    rng = np.random.default_rng(51100000 + k)
    bank = (t.arange(6, 9).repeat(3), t.arange(3).repeat_interleave(3), M)
    z = simulate(bank, n, 50100000 + k, 0.35, 0, False, 1.22, 2, 0.004, 0.75)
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


from itertools import product

rows = []
contrasts = []
for i in range(128):
    cal = [choose(*pair) for pair in sample(i, 0)]
    gains = np.empty((5, 5, 5))
    for j, (w, y) in enumerate(sample(i, 1)):
        high = w > 0.75
        v = np.mean(high * y)
        assert np.isclose(v, high.mean() * y[high].mean())
        for k, (stats, a) in enumerate(cal):
            gains[k, j] = a * v
            rows.append([i, k / 4, j / 4, *stats, high.sum(), *a, *gains[k, j]])
    matched = gains[np.arange(5), np.arange(5)]
    delta = matched[None, :, :] - gains
    assert not delta[np.arange(5), np.arange(5)].any()
    assert not delta[:, :, :2].any()
    k, j = np.indices((5, 5))
    lin = delta[:, :, 4]
    # Under the balanced off-diagonal design, the loss equals 5/4 of population covariance.
    accept = np.array([a[4] for _, a in cal])
    assert np.isclose(lin[k != j].mean(), np.cov(accept, matched[:, 1])[0, 1])
    contrasts.append(
        [
            lin[k > j].mean(),
            lin[k < j].mean(),
            (matched[:, 4] - matched[:, 2]).mean(),
            matched[:, 4].mean(),
        ]
    )
save(
    "blocks.csv",
    "block source target count mean se prediction test_high skip fixed greedy guard linear v_skip v_fixed v_greedy v_guard v_linear",
    rows,
)
x = np.array(rows).reshape(128, 5, 5, -1).swapaxes(1, 2)
assert np.isfinite(x).all()
assert np.array_equal(x[0, :, :, 1], np.indices((5, 5))[0] / 4)
assert np.array_equal(x[0, :, :, 2], np.indices((5, 5))[1] / 4)
data = []
for k, j in product(range(5), repeat=2):
    a = x[:, k, j, -5:].mean(0)
    b = x[:, j, j, -5:].mean(0)
    data.append([k / 4, j / 4, *a, *b[2:], b[-1] - a[-1]])
save(
    "matrix.csv",
    "source target skip fixed old_greedy old_guard old_linear current_greedy current_guard current_linear recovery",
    data,
)
tests = []
for name, d in zip(
    ["decline", "increase", "vs_greedy", "vs_skip"], np.array(contrasts).T
):
    h = student.ppf(1 - 0.05 / 8, 127) * d.std(ddof=1) / np.sqrt(128)
    tests.append(
        [
            name,
            d.mean(),
            d.mean() - h,
            d.mean() + h,
            int((d > 0).sum()),
            int((d == 0).sum()),
        ]
    )
save("tests.csv", "metric mean lower upper wins ties", tests)
print(np.array(data)[:, -1].reshape(5, 5))
print(np.mean([r for r in data if r[0] != r[1]], axis=0))
