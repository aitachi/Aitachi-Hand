"""Blind estimator, matched acquisition cost and blocked paired contrasts."""

import csv
import json
from collections import defaultdict
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
_, (mean, std, beta), _ = json.loads((G / "identify.json").read_text())
a = json.loads((G / "gate139.json").read_text())
assert [k for k, *_ in a] == [
    [s, d, k, i, j]
    for s in (88, 99)
    for d in (27, 28, 29)
    for k in ("round", "fillet90")
    for i in range(6)
    for j in range(8)
]
for k, x, e, v in a:
    assert len(v) == 5 and np.isfinite(v).all()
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
shape = (2, 3, 2, 6, 2, 4)
y = np.array([v for *_, v in a])[..., 0].reshape(*shape, 5)
e = np.array([np.nan if z is None else z for k, x, z, v in a]).reshape(shape)
eligible = np.isfinite(e)
gate = e < 2.5
base = y[..., 0]
# Repeat the budget calculation in every resampled panel. No material label in allocation.
w = np.random.default_rng(139).multinomial(6, [1 / 6] * 6, (20000, 3)) / 6


def block(x):
    v = x.mean((4, 5))
    return np.einsum("sdki,ndi->nsdk", v, w, optimize=True)


def probability(g, r):
    return np.divide(g, r, out=np.zeros_like(g, dtype=float), where=r > 0)


q = probability(gate.sum((3, 4, 5)), eligible.sum((3, 4, 5)))
p = probability(block(gate), block(eligible))
print("eligible gate base", eligible.sum(), gate.sum(), base.sum(), q.ravel())
rows = [
    [
        "arm",
        "eligible",
        "orders",
        "fixed",
        "all",
        "gate",
        "random_expected",
        "vs_random_pp",
        "lo",
        "hi",
        "vs_fixed_pp",
        "net_cost1pp",
        "s88_pp",
        "s99_pp",
        "mu11_pp",
        "mu12_pp",
    ]
]
for name, z in [
    ("exact", y[..., 1]),
    ("delay3", y[..., 2]),
    ("noise", y[..., 3:].mean(-1)),
]:
    delta = z - base
    assert np.all(delta[~eligible] == 0)
    contrast = (gate - eligible * q[..., None, None, None]) * delta * 100
    boot = 100 * (block(gate * delta) - p * block(delta)).mean((1, 2, 3))
    gain = gate * delta
    random = (base + eligible * q[..., None, None, None] * delta).sum()
    row = [
        name,
        eligible.sum(),
        gate.sum(),
        base.sum(),
        z.sum(),
        (base + gain).sum(),
        random,
        contrast.mean(),
        *np.percentile(boot, [2.5, 97.5]),
        100 * gain.mean(),
        100 * gain.mean() - gate.mean(),
        *contrast.mean((1, 2, 3, 4, 5)),
        *contrast.mean((0, 1, 2, 3, 5)),
    ]
    print(name, np.round(row[1:], 3))
    rows.append(row)
with (D / "gate139.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
with (D / "strata139.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "mu",
            "rolling_mm",
            "eligible",
            "orders",
            "fixed",
            "all",
            "wins",
            "losses",
            "selected_wins",
            "selected_losses",
        ]
    )
    for j in range(2):
        for k, rho in enumerate([2.1, 2.4, 2.8, 3.1]):
            b = base[..., j, k]
            r = y[..., j, k, 1]
            g = gate[..., j, k]
            row = [
                1.1 if not j else 1.2,
                rho,
                eligible[..., j, k].sum(),
                g.sum(),
                b.sum(),
                r.sum(),
                (r > b).sum(),
                (r < b).sum(),
                ((r > b) & g).sum(),
                ((r < b) & g).sum(),
            ]
            writer.writerow(row)
            print(*row)

# Conditional on the observed panel, draw the same number without replacement
# within each policy x diameter x shape block. Integrate the random policy exactly.


dist = {0: 1.0}
effect = y[..., 1] - base
for ix in product(range(2), range(3), range(2)):
    z = effect[ix][eligible[ix]]
    m = int(gate[ix].sum())
    up, down = int((z > 0).sum()), int((z < 0).sum())
    same = len(z) - up - down
    new = defaultdict(float)
    for a, b in product(range(up + 1), range(down + 1)):
        if 0 <= m - a - b <= same:
            prob = comb(up, a) * comb(down, b) * comb(same, m - a - b) / comb(len(z), m)
            for val, mass in dist.items():
                new[val + a - b] += mass * prob
    dist = new
assert np.isclose(sum(dist.values()), 1)
assert np.isclose(sum(v * p for v, p in dist.items()) + base.sum(), rows[1][6])
actual = (effect * gate).sum()
print("random at least gate", sum(p for v, p in dist.items() if v >= actual))
with (D / "allocation139.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["successes", "probability"])
    for v, mass in sorted(dist.items()):
        writer.writerow([int(base.sum() + v), mass])
