"""From dva run python audit04/run.py."""

import csv, sys
from pathlib import Path
import numpy as np
import torch as t
from scipy.stats import t as student

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from domain import M, simulate


def sample(i, s):
    n = [128, 128, 1024][s]
    k = 16 * i + s
    rng = np.random.default_rng(53100000 + k)
    bank = (t.arange(6, 9).repeat(3), t.arange(3).repeat_interleave(3), M)
    z = simulate(bank, n, 52100000 + k, 0.35, 0, False, 1.22, 2, 0.004, 0.75)
    a, b = 100 * z["y"][:, 1:4:2].cpu().numpy().astype(float).T
    q = z["forecast"][:, 0].cpu().numpy().astype(float)
    u, v, rank = rng.random((3, len(q)))
    return [(np.where(u < r, q, v), a, b, rank) for r in np.linspace(0, 1, 5)]


def history(w, a, b, _):
    return int(np.polyval(np.polyfit(w, b - a - 1, 1), 0.875) > 0)


def fit(treated, observed):
    x, y = observed[treated], observed[~treated]
    est = x.mean() - y.mean() - 1
    se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    return [est, se, int(est > 0), int(est > 1.645 * se)]


def pilot(w, a, b, rank):
    high = w > 0.75
    a, b = a[high], b[high]
    take = np.zeros(len(a), bool)
    take[np.argsort(rank[high])[: len(a) // 2]] = True
    observed = np.where(take, b, a)
    est, se, g, h = fit(take, observed)
    assert [est, se, g, h] == fit(
        take, np.where(take, np.where(take, b, np.nan), np.where(take, np.nan, a))
    )
    net = (observed - a).sum() - take.sum()
    gain = b - a - 1
    assert np.isclose(net, gain[take].sum())
    return [len(a), take.sum(), net, gain.sum(), est, se, g, h, int(gain.mean() > 0)]


def save(name, head, rows):
    with (out / name).open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(head.split())
        wr.writerows(rows)


rows = []
for i in range(160):
    old = [history(*p) for p in sample(i, 0)]
    gates = [pilot(*p) for p in sample(i, 1)]
    for j, (w, a, b, _) in enumerate(sample(i, 2)):
        high = w > 0.75
        test = (b - a - 1)[high].sum()
        rec = gates[j]
        refresh = (rec[2] + np.array(rec[-3:]) * test) / 10368
        for k, d in enumerate(old):
            if j != k:
                stale = d * (rec[3] + test) / 10368
                rows.append(
                    [i, k / 4, j / 4, d, *rec, high.sum(), test, stale, 0, *refresh]
                )
save(
    "blocks.csv",
    "block source target old_gate pilot_high paid pilot_net pilot_full estimate se open guard_open paired_open test_high test_full stale skip greedy guard paired",
    rows,
)
x = np.array(rows).reshape(160, 20, -1)
assert np.isfinite(x).all()
v = x[:, :, -5:].mean(1)
tests = []
for j, key in [(0, "stale"), (1, "skip"), (3, "guard"), (4, "paired")]:
    d = v[:, 2] - v[:, j]
    radius = student.ppf(1 - 0.05 / 8, 159) * d.std(ddof=1) / np.sqrt(160)
    tests.append(
        [
            key,
            v[:, 2].mean(),
            v[:, j].mean(),
            d.mean(),
            d.mean() - radius,
            d.mean() + radius,
            sum(d > 0),
            sum(d == 0),
        ]
    )
save("tests.csv", "reference greedy comparator diff lower upper wins ties", tests)
a = x.reshape(-1, 20)
summary = []
for r in [0, 0.25, 0.5, 0.75, 1, "all"]:
    z = a if r == "all" else a[a[:, 2] == r]
    summary.append(
        [
            r,
            *z[:, [5, 6, 10, 11, 12]].mean(0),
            np.mean(z[:, 10] * z[:, 14]) / 9216,
            *z[:, -5:].mean(0),
        ]
    )
save(
    "summary.csv",
    "target paid pilot_net open guard_open paired_open greedy_deployment stale skip greedy guard paired",
    summary,
)
