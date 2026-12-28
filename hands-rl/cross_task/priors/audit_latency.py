"""Delay sweeps with repeated measurements. Test the complete family on common starts."""

import csv
import functools
import json
import operator
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
a = sorted(
    json.loads((D / "../../geometry/latency_0.json").read_text())
    + json.loads((D / "../../geometry/latency_1.json").read_text())
)
assert len(a) == len({tuple(k) for k, v in a}) == 576
assert [tuple(k) for k, v in a] == [
    (s, d, p, i, j)
    for s in [11, 33, 66, 99]
    for d in [27, 28, 29]
    for p in ["fillet90", "mild", "round"]
    for i in range(4)
    for j in range(4)
]
for k, v in a:
    assert len(v) == 11
    for j in range(1, 11):
        end = 10 if j % 2 == 0 else 9
        delay = 2 * ((j + 1) // 2)
        if v[end][1] <= delay:
            assert v[j] == v[end]
x = np.array([v for k, v in a]).reshape(4, 3, 3, 4, 4, 11, 3)
y = x[..., 0]
assert np.isin(y, [0, 1]).all()
rng = np.random.default_rng(112)
s = rng.multinomial(4, [0.25] * 4, 50000) / 4
p = rng.multinomial(4, [0.25] * 4, (50000, 3)) / 4


def contrast(d):
    m = d.mean((2, 4))
    boot = np.einsum("ns,sdi,ndi->n", s, m, p, optimize=True) * 100 / 3
    return [
        int((d > 0).sum()),
        int((d < 0).sum()),
        100 * d.mean(),
        *np.percentile(boot, [2.5, 97.5]),
    ]


rows = [
    [
        "delay",
        "nominal",
        "prior",
        "prior_wins",
        "prior_losses",
        "delta_pp",
        "low",
        "high",
        "update_minus_hold_pp",
        "update_net_at_one_pp",
        "gross_vs_immediate_pp",
    ]
]
print("success by diameter", y.sum((0, 2, 3, 4)))
print("success by profile", y.sum((0, 1, 3, 4)))
for j in range(6):
    a0 = y[..., max(0, 2 * j - 1)]
    b = y[..., 2 * j]
    diff = contrast(b - a0)
    gain = 100 * (b - y[..., 10]).mean()
    row = [
        j * 2,
        a0.sum(),
        b.sum(),
        *diff,
        gain,
        gain - int(j < 5),
        100 * (b - y[..., 0]).mean(),
    ]
    print(np.round(row, 3))
    rows.append(row)
with (D / "latency.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
# Equal-weight summary over positive delays that deliver a reading.
g = (y[..., 2:9:2] - y[..., 1:8:2]).mean(-1)
print("average", contrast(g), "by size", g.mean((0, 2, 3, 4)) * 100)
print("excl28", 100 * g[:, [0, 2]].mean())
print("hold vs immediate exact", contrast(y[..., 10] - y[..., 0]))


# Changed policy seeds and starts, using a fixed profile rule selected on panel one.
h = sorted(
    functools.reduce(
        operator.iadd,
        [
            json.loads((D / f"../../geometry/profile_wait_{i}.json").read_text())
            for i in range(2)
        ],
        [],
    )
)
assert [(tuple(k), flag) for k, v, flag in h] == [
    ((seed, d, k, i, j), int(k == "round"))
    for seed in (22, 44, 77, 110)
    for d in range(26, 31)
    for k in ("fillet90", "mild", "round")
    for i in range(3)
    for j in range(4)
]
assert all(len(v) == 8 for k, v, flag in h)
z = np.array([v for k, v, flag in h]).reshape(4, 5, 3, 3, 4, 8, 3)[..., 0]
assert np.isin(z, [0, 1]).all()
low, high = z[..., ::2], z[..., 1::2]
rule = np.where(np.array([0, 0, 1])[None, None, :, None, None, None], high, low)
pos = rng.multinomial(3, [1 / 3] * 3, (50000, 5)) / 3
print("holdout totals", low.sum(), high.sum(), rule.sum(), low.size)
panel = [["contrast", "pp", "low", "high", "26", "27", "28", "29", "30"]]
for name, diff in [
    ("high-low", high - low),
    ("rule-low", rule - low),
    ("rule-high", rule - high),
    ("rule-random", rule - (2 * low + high) / 3),
]:
    m = diff.mean((2, 4, 5))
    boot = np.einsum("ns,sdi,ndi->n", s, m, pos, optimize=True) * 20
    row = [
        name,
        100 * m.mean(),
        *np.percentile(boot, [2.5, 97.5]),
        *m.mean((0, 2)) * 100,
    ]
    panel.append(row)
    print(
        name,
        np.round(row[1:], 3),
        "profiles",
        np.round(diff.mean((0, 1, 3, 4, 5)) * 100, 3),
    )
with (D / "profile_wait.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(panel)
