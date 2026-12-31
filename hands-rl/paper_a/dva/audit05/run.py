"""From dva run python audit05/run.py with CUDA."""

import sys, csv
from pathlib import Path
import numpy as np
import torch as t
from scipy.stats import t as student

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from domain import M, simulate


def sample(i, s):
    n = [128, 1024][s]
    k = 16 * i + s
    rng = np.random.default_rng(55100000 + k)
    bank = (t.arange(6, 9).repeat(3), t.arange(3).repeat_interleave(3), M)
    z = simulate(bank, n, 54100000 + k, 0.35, 0, False, 1.22, 2, 0.004, 0.75)
    a, b = 100 * z["y"][:, 1:4:2].cpu().numpy().astype(float).T
    q = z["forecast"][:, 0].cpu().numpy().astype(float)
    f = z["f0"].cpu().numpy().astype(float)
    assert f.shape == (9 * n, 11)
    u, v, rank = rng.random((3, len(q)))
    return [(np.where(u < r, q, v) > 0.75, a, b, rank, f) for r in np.linspace(0, 1, 5)]


def predict(f, y):
    x = np.column_stack([f, f * f])
    p = np.empty_like(y)
    for j in (0, 1):
        test = np.arange(len(y)) % 2 == j
        z = x[~test]
        X = (x - z.mean(0)) / z.std(0).clip(1e-6)
        tr = X[~test]
        m = y[~test].mean()
        w = np.linalg.solve(tr.T @ tr + 10 * np.eye(x.shape[1]), tr.T @ (y[~test] - m))
        p[test] = m + X[test] @ w
    return p


def estimate(high, take, f, observed):
    x, y = observed[take], observed[high & ~take]
    raw = x.mean() - y.mean() - 1
    se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    p = predict(f, observed)
    corrected = raw - (p[take].mean() - p[high & ~take].mean())
    return raw, se, corrected


def pilot(high, a, b, rank, f):
    take = np.zeros(len(a), bool)
    take[np.flatnonzero(high)[np.argsort(rank[high])[: high.sum() // 2]]] = True
    observed = np.where(take, b, a)
    raw, se, adj = estimate(high, take, f, observed)
    truth = (b - a - 1)[high].mean()
    net = (observed - a).sum() - take.sum()
    assert np.isclose(net, (b - a - 1)[take].sum())
    return [
        high.sum(),
        take.sum(),
        net,
        truth,
        raw,
        se,
        adj,
        int(raw > 0),
        int(raw > 1.645 * se),
        int(adj > 0),
    ]


def save(name, head, rows):
    with (out / name).open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(head.split())
        wr.writerows(rows)


rows = []
for i in range(160):
    data = sample(i, 0)
    if i == 0:
        _, a, b, _, f = data[0]
        for j in (0, 1):
            idx = np.arange(len(a)) % 2 == j
            assert np.array_equal(
                predict(f, a)[idx], predict(f, np.where(idx, b, a))[idx]
            )
    rules = [pilot(*p) for p in data]
    for j, (high, a, b, _, _) in enumerate(sample(i, 1)):
        v = (b - a - 1)[high].sum()
        p = rules[j]
        net = (p[2] + np.array(p[-3:]) * v) / 10368
        rows.append([i, j / 4, *p, v, (p[4] - p[3]) ** 2, (p[6] - p[3]) ** 2, *net])
save(
    "blocks.csv",
    "block reliability high paid pilot_net truth raw se adjusted raw_gate guard_gate adjusted_gate deployment_total raw_mse adjusted_mse raw_net guard_net adjusted_net",
    rows,
)
x = np.array(rows).reshape(160, 5, -1)
assert np.isfinite(x).all()
v = x.mean(1)
tests = []
for key, d in zip(
    ["mse_reduction", "vs_raw", "vs_guard", "vs_skip"],
    [v[:, 13] - v[:, 14], v[:, 17] - v[:, 15], v[:, 17] - v[:, 16], v[:, 17]],
):
    radius = student.ppf(1 - 0.05 / 8, 159) * d.std(ddof=1) / np.sqrt(160)
    tests.append(
        [key, d.mean(), d.mean() - radius, d.mean() + radius, sum(d > 0), sum(d == 0)]
    )
save("tests.csv", "metric mean lower upper wins ties", tests)
save(
    "summary.csv",
    "reliability paid pilot_net raw_gate guard_gate adjusted_gate raw_mse adjusted_mse raw_net guard_net adjusted_net",
    [
        [r, *z[:, [3, 4, 9, 10, 11, 13, 14, 15, 16, 17]].mean(0)]
        for r, z in zip([0, 0.25, 0.5, 0.75, 1, "all"], [*x.transpose(1, 0, 2), v])
    ],
)
