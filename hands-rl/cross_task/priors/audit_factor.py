"""Matched 2^3 start ablations. Replicates from the preceding panel are marked."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def load(name):
    pairs = [
        (tuple(k), v)
        for i in range(2)
        for k, v in json.loads((D / f"../../geometry/{name}_{i}.json").read_text())
    ]
    assert len(dict(pairs)) == len(pairs)
    return dict(pairs)


old = load("fresh_wait")
data = load("factor")
keys = [
    (s, d, "fillet90", i, j, 116000000)
    for s in (55, 88)
    for d in (27, 28, 29)
    for i in range(12)
    for j in range(4)
]
assert set(keys) == set(data)
for k in keys:
    assert data[k][7][:2] == old[k][2:4], k
x = np.array([data[k] for k in keys])
assert x.shape == (288, 8, 4, 3) and np.isin(x[..., 0], [0, 1]).all()
y = x[..., 0].reshape(2, 3, 12, 4, 8, 4)
assert not np.any(np.ptp(y[..., 0, :], axis=2))
rng = np.random.default_rng(118)
w = rng.multinomial(12, [1 / 12] * 12, (50000, 3)) / 12


def interval(a):
    z = a.mean((0, 3)) * 100
    return [z.mean(), *np.percentile(np.einsum("di,ndi->n", z, w) / 3, [2.5, 97.5])]


delta = y[..., 1] - y[..., 0]
rows = [
    [
        "mask",
        "wait_low",
        "wait_high",
        "immediate",
        "hold_high",
        "delta",
        "lo",
        "hi",
        "buy_vs_hold",
        "buy_lo",
        "buy_hi",
    ]
]
for mask in range(8):
    z = y[..., mask, :]
    row = [
        mask,
        *z.sum((0, 1, 2, 3)),
        *interval(delta[..., mask]),
        *interval(z[..., 2] - z[..., 3]),
    ]
    print(np.round(row, 2))
    rows.append(row)
for bit in (1, 2, 4):
    plus = [i for i in range(8) if i & bit]
    minus = [i - bit for i in plus]
    print(
        "bit",
        bit,
        "change in high-low",
        np.round(interval((delta[..., plus] - delta[..., minus]).mean(-1)), 3),
        "full-minus-drop",
        np.round(interval(delta[..., 7] - delta[..., 7 - bit]), 3),
    )
confirm = load("yaw")
keys = [
    (s, d, "fillet90", i, j, 119000000)
    for s in (33, 77)
    for d in (27, 28, 29)
    for i in range(24)
    for j in range(4)
]
assert set(keys) == set(confirm)
x = np.array([confirm[k] for k in keys])
assert x.shape == (576, 2, 4, 3) and np.isin(x[..., 0], [0, 1]).all()
y = x[..., 0].reshape(2, 3, 24, 4, 2, 4)
w = rng.multinomial(24, [1 / 24] * 24, (50000, 3)) / 24
delta = y[..., 1] - y[..., 0]
for i in (0, 1):
    z = y[..., i, :]
    row = [
        f"test_{i + 6}",
        *z.sum((0, 1, 2, 3)),
        *interval(delta[..., i]),
        *interval(z[..., 2] - z[..., 3]),
    ]
    print(row[0], np.round(row[1:], 3))
    rows.append(row)
print("test yaw interaction", np.round(interval(delta[..., 1] - delta[..., 0]), 3))
with (D / "factor.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
