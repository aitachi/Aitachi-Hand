"""Diameter-specific fixed rule. Combine only unique, preselected arms."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"


def read(name):
    return json.loads((G / (name + ".json")).read_text())


_, (mean, std, beta), _ = read("identify")
cells = {}
for file in ["range141", "verify141"]:
    for key, arms in read(file):
        for arm in arms:
            ix = (*key, arm[0])
            assert ix not in cells
            cells[ix] = arm
assert len(cells) == 1152
out = []
for s in (55, 110):
    for d in (26, 30):
        for k in ("round", "mild"):
            for i in range(8):
                for j in range(8):
                    for p in ({26: 14, 30: 21}[d], int(d == 30)):
                        _, x, e, b, r = cells[s, d, k, i, j, p]
                        for z in (b, r):
                            ok, t, guard, spin, peak, pairs, n = z
                            assert (
                                np.isfinite(z).all() and ok in (0, 1) and 1 <= t <= 20
                            )
                            assert not ok or (
                                n == 4060
                                and t == 20
                                and 360 <= spin <= 370
                                and peak < 6
                                and pairs >= 2
                            )
                        if e is None:
                            assert b == r and b[1] <= 4
                        else:
                            assert (
                                len(x) == 4
                                and b[1] > 4
                                and abs(
                                    e
                                    - np.clip(
                                        np.r_[1.0, (np.ravel(x) - mean) / std] @ beta,
                                        2.0,
                                        3.2,
                                    )
                                )
                                < 1e-10
                            )
                        out.append(
                            [
                                b[0],
                                r[0],
                                int(e is not None),
                                int(e is not None and e < 2.5),
                                int(b[4] >= 6),
                                int(b[5] < 2),
                            ]
                        )
y = np.array(out).reshape(2, 2, 2, 8, 2, 4, 2, 6)
w = np.random.default_rng(141).multinomial(8, [1 / 8] * 8, (30000, 2)) / 8


def stats(x):
    v = x.mean((0, 2, 4, 5))
    return [
        100 * v.mean(),
        *np.percentile(50 * np.einsum("di,ndi->n", v, w), [2.5, 97.5]),
    ]


with (D / "range141.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "range",
            "arm",
            "hits",
            "wins",
            "losses",
            "pp",
            "lo",
            "hi",
            "d26",
            "d30",
            "mu11",
            "mu12",
            "s55",
            "s110",
            "over",
            "gap",
        ]
    )
    for label, sl in [("low", slice(2)), ("high", slice(2, 4)), ("all", slice(None))]:
        z = y[:, :, :, :, :, sl, :, :]
        ref = z[..., 0, 0]
        for h, arm in enumerate(("original", "diameter")):
            b, r, can, buy, over, gap = np.moveaxis(z[..., h, :], -1, 0)
            row = [
                label,
                arm,
                b.sum(),
                (b > ref).sum(),
                (b < ref).sum(),
                *stats(b - ref),
                *b.sum((0, 2, 3, 4, 5)),
                *b.sum((0, 1, 2, 3, 5)),
                *b.sum((1, 2, 3, 4, 5)),
                over.sum(),
                gap.sum(),
            ]
            writer.writerow(row)
            print(
                label,
                arm,
                np.round(row[2:], 3),
                "allread",
                r.sum(),
                "gate",
                (b + buy * (r - b)).sum(),
                "orders",
                buy.sum(),
            )


# One early binary measurement, purchased before setting the mount.
# Class-conditional, symmetric errors are integrated over the two observed outcomes.
b = y[..., 0, 0]
a = y[..., 1, 0]
high = np.broadcast_to(np.arange(4) >= 2, b.shape)
with (D / "routing141.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        ["error", "arm", "expected_hits", "vs_diameter_pp", "lo", "hi", "net_cost1pp"]
    )
    for error in (0, 0.1, 0.2, 0.25, 0.3, 0.5):
        q = np.where(high, 1 - error, error)
        hits = b + q * (a - b)
        delta = stats(hits - a)
        print(error, hits.sum(), np.round(delta, 3))
        writer.writerow([error, "early", hits.sum(), *delta, delta[0] - 1])
    for name, h in [("original", 0), ("diameter", 1)]:
        base, r, can, g, _, _ = np.moveaxis(y[..., h, :], -1, 0)
        q = g.sum((3, 4, 5)) / can.sum((3, 4, 5))
        for rule, mask in [
            ("all", can),
            ("gate", g),
            ("random", can * q[..., None, None, None]),
        ]:
            hits = base + mask * (r - base)
            delta = stats(hits - a)
            print(name, rule, hits.sum(), mask.sum(), delta[0] - mask.mean())
            writer.writerow(
                ["", name + "_" + rule, hits.sum(), *delta, delta[0] - mask.mean()]
            )

# Hindsight envelope across available fixed policies for each diameter.
hybrid = a.copy()
hybrid[:, 0] = b[:, 0]
assert hybrid.sum() == 139
for err in (0, 0.1, 0.2):
    routed = b + np.where(high, 1 - err, err) * (a - b)
    print("against post hoc hybrid", err, stats(routed - hybrid))
for d in range(2):
    print(
        "diameter and ranges",
        d,
        [(b[:, d, ..., k].sum(), a[:, d, ..., k].sum()) for k in range(4)],
    )
