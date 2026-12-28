"""Blind estimator, matched acquisition cost and blocked paired contrasts."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
_, (mean, std, beta), _ = json.loads((G / "identify.json").read_text())
a = sorted(
    r for rank in (0, 1) for r in json.loads((G / f"blind121_{rank}.json").read_text())
)
assert [k for k, *_ in a] == [
    [s, d, k, i, j]
    for s in (66, 110)
    for d in (27, 28, 29)
    for k in ("fillet90", "mild", "round")
    for i in range(8)
    for j in range(4)
]
for k, x, e, v in a:
    assert len(v) == 6 and all(z[0] in (0, 1) for z in v)
    if e is None:
        assert v[0][1] <= 4 and all(r == v[0] for r in v)
    else:
        assert len(x) == 4 and v[0][1] > 4
        assert (
            abs(e - np.clip(np.r_[1.0, (np.ravel(x) - mean) / std] @ beta, 2.0, 3.2))
            < 1e-10
        )
        assert v[-1] == v[2 if e < 2.5 else 0]
shape = (2, 3, 3, 8, 2, 2)
y = np.array([v for *_, v in a])[..., 0].reshape(*shape, 6)
e = np.array([np.nan if z is None else z for k, x, z, v in a]).reshape(shape)
eligible = np.isfinite(e)
gate = e < 2.5
q = gate.sum() / eligible.sum()
rng = np.random.default_rng(121)
w = rng.multinomial(8, [1 / 8] * 8, (50000, 3)) / 8


def ci(x):
    z = x.mean((0, 2, 4, 5)) * 100
    return [z.mean(), *np.percentile(np.einsum("di,ndi->n", z, w) / 3, [2.5, 97.5])]


rows = [
    [
        "arm",
        "hits",
        "wins",
        "losses",
        "pp",
        "lo",
        "hi",
        "mu1.2",
        "mu0.85",
        "fillet90",
        "mild",
        "round",
        "cost1pp",
    ]
]
for i, name in enumerate(("hold", "infer", "read", "net", "feedback", "gate")):
    z = y[..., i] - y[..., 0]
    rate = gate.mean() if i == 5 else eligible.mean() if i in (2, 3, 4) else 0
    row = [
        name,
        y[..., i].sum(),
        (z > 0).sum(),
        (z < 0).sum(),
        *ci(z),
        *z.mean((0, 1, 2, 3, 5)) * 100,
        *z.mean((0, 1, 3, 4, 5)) * 100,
        100 * z.mean() - rate,
    ]
    rows.append(row)
    print(name, np.round(row[1:], 3))
print(
    "live",
    eligible.sum(),
    "alerts",
    gate.sum(),
    "true alerts by mu",
    gate[..., 0].sum((0, 1, 2, 3)),
    "false",
    gate[..., 1].sum((0, 1, 2, 3)),
)
for j in range(2):
    z = e[..., j, :]
    if not np.isfinite(z).any():
        print("No episode reached the fifth call", j)
        continue
    print(
        "eligible by rho",
        np.isfinite(z).sum((0, 1, 2, 3)),
        "mae",
        np.nanmean(abs(z - [2.15, 3.15])),
        "constant",
        np.nanmean(abs(z * 0 + 3 - [2.15, 3.15])),
    )
print(
    "vs equal-rate",
    np.round(ci(y[..., 5] - y[..., 0] - q * (y[..., 2] - y[..., 0])), 3),
)
with (D / "blind121.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)


b = sorted(json.loads((G / "ladder122.json").read_text()))
assert [k for k, *_ in b] == [
    [s, d, k, i, j]
    for s in (22, 88)
    for d in (27, 28, 29)
    for k in ("fillet90", "mild", "round")
    for i in range(6)
    for j in range(12)
]
for key, x, est, v in b:
    assert len(v) == 4 and all(r[0] in (0, 1) for r in v)
    if est is None:
        assert v[0][1] <= 4 and v[0] == v[1] == v[2]
    else:
        assert len(x) == 4 and v[0][1] > 4
        assert (
            abs(est - np.clip(np.r_[1.0, (np.ravel(x) - mean) / std] @ beta, 2.0, 3.2))
            < 1e-10
        )
        assert v[2] == v[1 if est < 2.5 else 0]
shape = (2, 3, 3, 6, 6, 2)
y = np.array([v for *_, v in b])[..., 0].reshape(*shape, 4)
e = np.array([np.nan if z is None else z for k, x, z, v in b]).reshape(shape)
eligible = np.isfinite(e)
gate = e < 2.5
w = rng.multinomial(6, [1 / 6] * 6, (50000, 3)) / 6
rows = [
    [
        "mu",
        "eligible",
        "alerts",
        "hold",
        "delayed",
        "gate",
        "immediate",
        "gate_minus_random_pp",
        "alert_low_rho",
        "alert_high_rho",
    ]
]
for j, mu in enumerate((0.85, 0.95, 1.0, 1.05, 1.1, 1.2)):
    z = y[..., j, :, :]
    live = eligible[..., j, :].sum()
    buys = gate[..., j, :].sum()
    counts = z.sum((0, 1, 2, 3, 4))
    row = [
        mu,
        live,
        buys,
        *counts,
        100
        * (counts[2] - counts[0] - (counts[1] - counts[0]) * buys / max(1, live))
        / 216,
        *gate[..., j, :].sum((0, 1, 2, 3)),
    ]
    rows.append(row)
    print(np.round(row, 3))
print("total", y.sum(tuple(range(6))), eligible.sum(), gate.sum())
for j in (1, 2, 3):
    print("vs hold", j, np.round(ci(y[..., j] - y[..., 0]), 3))
print(
    "gate vs uniform",
    np.round(
        ci(
            y[..., 2]
            - y[..., 0]
            - gate.sum() / eligible.sum() * (y[..., 1] - y[..., 0])
        ),
        3,
    ),
)
print("read vs gate discordant", np.count_nonzero(y[..., 1] != y[..., 2]))
with (D / "ladder122.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
