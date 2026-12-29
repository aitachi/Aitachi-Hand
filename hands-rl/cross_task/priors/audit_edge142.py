"""Paired testing with a shape prior, pregrasp material bit and late measurement."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
_, (mean, std, beta), _ = json.loads((G / "identify.json").read_text())
a = json.loads((G / "edge142.json").read_text())
mus = [1.1, 1.15, 1.2]
rho = [2.4, 2.8, 3.0, 3.05, 3.1, 3.15]
assert [k for k, _ in a] == [
    [s, 26, k, i, j]
    for s in (11, 99)
    for k in ("round", "mild")
    for i in range(6)
    for j in range(18)
]
out = []
for key, arms in a:
    assert [x[0] for x in arms] == [14, 0]
    for p, x, e, b, r in arms:
        if e is None:
            assert b == r and b[1] <= 4
        else:
            assert (
                len(x) == 4
                and b[1] > 4
                and abs(
                    e - np.clip(np.r_[1.0, (np.ravel(x) - mean) / std] @ beta, 2.0, 3.2)
                )
                < 1e-10
            )
        for ok, t, g, spin, peak, pairs, n in (b, r):
            assert np.isfinite([ok, t, g, spin, peak, pairs, n]).all()
            assert ok in (0, 1) and 1 <= t <= 20
            assert not ok or (
                n == 4060 and t == 20 and 360 <= spin <= 370 and peak < 6 and pairs >= 2
            )
        if rho[key[-1] % 6] == 3:
            assert b == r
        out.append(
            [b[0], r[0], e is not None, e is not None and e < 2.5, b[4] >= 6, b[5] < 2]
        )
y = np.array(out).reshape(2, 2, 6, 3, 6, 2, 6)
mild = np.arange(2)[None, :, None, None, None] == 1
high = np.array(rho)[None, None, None, None, :] >= 2.8
v = np.where(mild[..., None], y[..., 1, :], y[..., 0, :])
base, late, can, buy, _, _ = np.moveaxis(v, -1, 0)
alt = y[..., 1, 0]
early = np.where(high, alt, base)
gate = base + buy * (late - base)
q = buy.sum((2, 3, 4)) / can.sum((2, 3, 4))
rand = base + q[..., None, None, None] * can * (late - base)
w = np.random.default_rng(142).multinomial(6, [1 / 6] * 6, 30000) / 6
rows = [
    [
        "arm",
        "orders",
        "hits",
        "wins",
        "losses",
        "pp",
        "lo",
        "hi",
        "net_pp",
        "s11",
        "s99",
    ]
]
for name, z, n in [
    ("shape", base, 0),
    ("pose0", alt, 0),
    ("early", early, 216),
    ("early_random", (base + early) / 2, 216),
    ("late", late, can.sum()),
    ("gate", gate, buy.sum()),
    ("late_random", rand, buy.sum()),
]:
    delta = z - base
    draws = 100 * w @ delta.mean((0, 1, 3, 4))
    row = [
        name,
        n,
        z.sum(),
        (delta > 0).sum(),
        (delta < 0).sum(),
        delta.mean() * 100,
        *np.percentile(draws, [2.5, 97.5]),
        delta.mean() * 100 - n / 432,
        *z.sum((1, 2, 3, 4)),
    ]
    rows.append(row)
    print(name, np.round(row[1:], 3))
cells = [
    ["mu", "rolling", "prior", "early", "late", "gate", "round_delta", "mild_delta"]
]
for j, mu in enumerate(mus):
    for k, r in enumerate(rho):
        cells.append(
            [
                mu,
                r,
                *[z[..., j, k].sum() for z in (base, early, late, gate)],
                *(early - base)[..., j, k].sum((0, 2)),
            ]
        )
for name, data in [("edge", rows), ("grid", cells)]:
    with (D / f"{name}142.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(data)
print("gain matrix", (early - base).sum((0, 1, 2)))
for sd in [0, 0.05, 0.1, 0.2]:
    from math import erf

    probs = np.array(
        [
            float(r >= 2.8) if not sd else 0.5 * (1 + erf((r - 2.6) / (sd * 2**0.5)))
            for r in rho
        ]
    )
    print("sd", sd, "net", 100 * ((alt - base) * probs).mean() - 0.5)
