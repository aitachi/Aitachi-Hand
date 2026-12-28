"""Holdout: include every reset, match acquisition volume within each bootstrap draw."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
_, (mean, std, beta), _ = json.loads((G / "identify.json").read_text())


def audit(tag, seeds, n, nmu):
    records = sorted(json.loads((G / f"{tag}.json").read_text()))
    assert [k for k, *_ in records] == [
        [s, d, k, i, j]
        for s in seeds
        for d in (27, 28, 29)
        for k in ("fillet90", "mild", "round")
        for i in range(n)
        for j in range(4)
    ]
    for key, x, est, v in records:
        assert len(v) == 4 and all(r[0] in (0, 1) for r in v)
        if est is None:
            assert v[0][1] <= 4 and v[0] == v[1] == v[2]
        else:
            assert len(x) == 4 and v[0][1] > 4
            assert (
                abs(
                    est
                    - np.clip(np.r_[1.0, (np.ravel(x) - mean) / std] @ beta, 2.0, 3.2)
                )
                < 1e-10
            )
            assert v[2] == v[1 if est < 2.5 else 0]
    shape = (4, 3, 3, n, nmu, 4 // nmu)
    y = np.array([v for *_, v in records])[..., 0].reshape(*shape, 4)
    e = np.array([np.nan if z is None else z for k, x, z, v in records]).reshape(shape)
    eligible = np.isfinite(e)
    gate = e < 2.5
    rng = np.random.default_rng(123)
    w = rng.multinomial(n, [1 / n] * n, (50000, 3)) / n
    s = rng.multinomial(4, [0.25] * 4, 50000) / 4

    def means(v):
        z = v.mean((2, 4, 5))
        return np.r_[z.mean(), np.einsum("ns,sdi,ndi->n", s, z, w, optimize=True) / 3]

    def summary(delta):
        return [delta[0] * 100, *np.percentile(delta[1:] * 100, [2.5, 97.5])]

    p = means(gate)
    q = means(eligible)
    hold, read, route, now = [means(y[..., j]) for j in range(4)]
    matched = hold + (read - hold) * p / q
    rows = [["contrast", "delta_pp", "lo", "hi"]]
    for name, v in [
        ("delayed-hold", read - hold),
        ("gate-hold", route - hold),
        ("now-hold", now - hold),
        ("gate-delayed", route - read),
        ("gate-matched", route - matched),
        ("gate-net-hold", route - hold - 0.01 * p),
        ("gate-net-delayed", route - read + 0.01 * (q - p)),
    ]:
        rows.append([name, *summary(v)])
        print(name, np.round(rows[-1][1:], 3))
    print(
        "calls",
        eligible.sum(),
        gate.sum(),
        "by rolling",
        gate.sum((0, 1, 2, 3, 4)),
        eligible.sum((0, 1, 2, 3, 4)),
    )
    for axis in [None, 0, 2, 4, 5]:
        print(axis, y.sum(tuple(i for i in range(6) if i != axis)))
    print(
        "wins/loss",
        [
            (int((y[..., 2] > y[..., i]).sum()), int((y[..., 2] < y[..., i]).sum()))
            for i in (0, 1, 3)
        ],
    )
    with (D / f"{tag}.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


audit("verify123", (33, 55, 77, 99), 10, 2)
audit("middle124", (44, 66, 88, 110), 6, 1)
