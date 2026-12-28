"""Fixed-policy contrasts. Bootstrap complete reset blocks within each diameter."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
pairs = [
    (tuple(k), v)
    for rank in range(2)
    for k, v in json.loads((D / f"../../geometry/path120_{rank}.json").read_text())
]
pairs.sort()
assert [k for k, v in pairs] == [
    (s, d, k, i, j, 120500000)
    for s in (44, 99)
    for d in (27, 28, 29)
    for k in ("fillet90", "mild", "round")
    for i in range(10)
    for j in range(4)
]
x = np.array([v for k, v in pairs])
assert x.shape == (720, 8, 3) and np.isin(x[..., 0], [0, 1]).all()
y = x[..., 0].reshape(2, 3, 3, 10, 4, 8)
w = np.random.default_rng(120).multinomial(10, [0.1] * 10, (50000, 3)) / 10


def ci(v):
    z = v.mean((0, 2, 4)) * 100
    return [z.mean(), *np.percentile(np.einsum("di,ndi->n", z, w) / 3, [2.5, 97.5])]


rows = [
    [
        "arm",
        "passes",
        "wins",
        "losses",
        "vs_prior",
        "lo",
        "hi",
        "fillet90_pp",
        "mild_pp",
        "round_pp",
    ]
]
for i, name in enumerate(
    [
        "high",
        "exact",
        "net_only",
        "feedback_only",
        "low",
        "noise",
        "positive_bias",
        "negative_bias",
    ]
):
    a = y[..., i]
    v = a - y[..., 0]
    rows.append(
        [
            name,
            a.sum(),
            (v > 0).sum(),
            (v < 0).sum(),
            *ci(v),
            *v.mean((0, 1, 3, 4)) * 100,
        ]
    )
    print(name, np.round(rows[-1][1:], 2))
print("interaction", np.round(ci(y[..., 1] + y[..., 0] - y[..., 2] - y[..., 3]), 3))
print("exact - high by rho", (y[..., 1] - y[..., 0]).mean((0, 1, 2, 3)) * 100)
with (D / "path120.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
