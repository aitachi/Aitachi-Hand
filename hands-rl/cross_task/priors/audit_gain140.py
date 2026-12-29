"""Blind estimator, matched acquisition cost and blocked paired contrasts."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
_, (mean, std, beta), _ = json.loads((G / "identify.json").read_text())
a = json.loads((G / "gate140.json").read_text())
assert [k for k, *_ in a] == [
    [s, d, k, i, j]
    for s in (33, 77)
    for d in (26, 30)
    for k in ("round", "mild")
    for i in range(8)
    for j in range(8)
]
for k, x, e, v in a:
    assert len(v) == 3 and np.isfinite(v).all()
    for ok, t, guard, spin, peak, pairs, n in v:
        assert ok in (0, 1) and 1 <= t <= 20
        assert not ok or (
            n == 4060 and t == 20 and 360 <= spin <= 370 and peak < 6 and pairs >= 2
        )
    if e is None:
        assert v[0][1] <= 4 and all(r == v[0] for r in v)
    else:
        assert len(x) == 4 and v[0][1] > 4
        assert (
            abs(e - np.clip(np.r_[1.0, (np.ravel(x) - mean) / std] @ beta, 2.0, 3.2))
            < 1e-10
        )
    if v[0][1] <= 7:
        assert v[2] == v[0]

# Fit one ridge model on paired gains from panel 139. Only eligible prefixes enter.
train = [r for r in json.loads((G / "gate139.json").read_text()) if r[2] is not None]
assert len(train) == 402 and {r[0][0] for r in train} == {88, 99}
features = np.array([np.ravel(r[1]) for r in train])
mu = features.mean(0)
scale = features.std(0)
scale[scale < 1e-8] = 1
x = (features - mu) / scale
target = np.array([r[3][1][0] - r[3][0][0] for r in train])
coef = np.linalg.solve(
    x.T @ x + len(train) * np.eye(40), x.T @ (target - target.mean())
)


def score(prefix):
    return target.mean() + ((np.ravel(prefix) - mu) / scale) @ coef


shape = (2, 2, 2, 8, 2, 4)
scores = np.array([score(p) if e is not None else -np.inf for k, p, e, v in a]).reshape(
    shape
)
est = np.array([e if e is not None else np.nan for k, p, e, v in a]).reshape(shape)
eligible = np.isfinite(est)
gate = est < 2.5
y = np.array([v for k, p, e, v in a])[..., 0].reshape(*shape, 3)
base = y[..., 0]
w = np.random.default_rng(140).multinomial(8, [1 / 8] * 8, (30000, 2)) / 8


def means(z):
    return np.einsum("sdki,ndi->nsdk", z.mean((4, 5)), w, optimize=True)


def ratio(g, n):
    return np.divide(g, n, out=np.zeros_like(g, dtype=float), where=n > 0)


rows = [
    [
        "timing",
        "rule",
        "eligible",
        "orders",
        "hits",
        "wins",
        "losses",
        "random_expected",
        "vs_random_pp",
        "lo",
        "hi",
        "net_vs_fixed_pp",
        "fixed_lo",
        "fixed_hi",
        "s33_net",
        "s77_net",
    ]
]
for j, timing in enumerate(["now", "delayed"], 1):
    delta = y[..., j] - base
    assert np.all(delta[~eligible] == 0)
    for name, buy in [
        ("fixed", np.zeros_like(gate)),
        ("all", eligible),
        ("mismatch", gate),
        ("gain", scores > 0.01),
    ]:
        q = ratio(buy.sum((3, 4, 5)), eligible.sum((3, 4, 5)))
        rand = base + q[..., None, None, None] * delta
        gain = buy * delta
        diff = 100 * (base + gain - rand).mean()
        boot = 100 * (
            means(gain) - ratio(means(buy), means(eligible)) * means(delta)
        ).mean((1, 2, 3))
        net = 100 * gain - buy.astype(float)
        row = [
            timing,
            name,
            eligible.sum(),
            buy.sum(),
            (base + gain).sum(),
            (gain > 0).sum(),
            (gain < 0).sum(),
            rand.sum(),
            diff,
            *np.percentile(boot, [2.5, 97.5]),
            net.mean(),
            *np.percentile(means(net).mean((1, 2, 3)), [2.5, 97.5]),
            *net.mean((1, 2, 3, 4, 5)),
        ]
        print(timing, name, np.round(row[2:], 3))
        rows.append(row)
with (D / "gain140.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
with (D / "strata140.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        ["mu", "rho", "eligible", "fixed", "read", "mismatch", "gain", "gain_orders"]
    )
    for j in range(2):
        for k, rho in enumerate([2.1, 2.4, 2.8, 3.1]):
            idx = (..., j, k)
            delta = y[..., 1] - base
            z = [
                eligible,
                base,
                y[..., 1],
                base + gate * delta,
                base + (scores > 0.01) * delta,
                scores > 0.01,
            ]
            writer.writerow([[1.1, 1.2][j], rho, *[int(t[idx].sum()) for t in z]])

first = json.loads((G / "first140.json").read_text())
assert len(first) == len(a)
for (k, x, e, v), orig in zip(first, a, strict=True):
    assert k == orig[0] and x[0] == orig[1][0] and len(v) == 1 and np.isfinite(v).all()
    ok, t, guard, spin, peak, pairs, n = v[0]
    assert ok in (0, 1) and 1 <= t <= 20
    assert not ok or (
        n == 4060 and t == 20 and 360 <= spin <= 370 and peak < 6 and pairs >= 2
    )
early = np.array([v[0][0] for k, x, e, v in first]).reshape(shape)
with (D / "timing140.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "mu",
            "rho",
            "fixed",
            "call1",
            "call5",
            "call8",
            "prior_early_exits",
            "rescued_early_exits",
        ]
    )
    for j in range(2):
        for k, rho in enumerate([2.1, 2.4, 2.8, 3.1]):
            z = [base, early, y[..., 1], y[..., 2], ~eligible, early * (~eligible)]
            writer.writerow([[1.1, 1.2][j], rho, *[int(t[..., j, k].sum()) for t in z]])
for z in [early, y[..., 1], y[..., 2]]:
    print(
        "universal",
        z.sum(),
        (z > base).sum(),
        (z < base).sum(),
        np.percentile(100 * means(z - base).mean((1, 2, 3)), [2.5, 97.5]),
    )
