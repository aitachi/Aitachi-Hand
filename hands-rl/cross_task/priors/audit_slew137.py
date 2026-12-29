"""Reconstruct stroke filtering, load safety and clipping for each closed-loop trial."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
a = json.loads(gzip.decompress((D / "../../handoff/slew137.json.gz").read_bytes()))
assert [c for c, _ in a] == [
    [d, j, 137000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s]
    for d in (26, 30)
    for j in (0, 3)
    for k, s in enumerate(("round", "hex"))
    for i in range(2)
]
rows = [
    [
        "limit",
        "seed",
        "shape",
        "diameter",
        "mu",
        "clipped_rate",
        "full",
        "ok",
        "spin",
        "peak",
        "missing_ms",
        "thumb",
        "index",
        "middle",
        "bounded_index",
        "long_index",
        "sweep_index",
        "max_index_return",
    ]
]
for c, arms in a:
    assert [r[0] for r in arms] == [0.0045, 0.009]
    for rate, r, tape, x in arms:
        v = np.asarray(tape)
        y = np.asarray(x)
        assert (
            r["case"] == c
            and y.shape == (r["steps"], 6)
            and v.shape == (r["steps"] - 300, 2)
        )
        assert np.isfinite(v).all() and np.isfinite(y).all()
        assert np.allclose(v[:, 1], np.maximum(0, v[:, 0] - rate))
        assert np.allclose(y[:300], arms[0][-1][:300])
        assert np.isclose(r["peak"], y[:, :3].max()) and r["launch"] > 0
        cnt = (y[r["launch"] :, :3] > 0.001).sum(1)
        assert cnt.min() == r["min_pairs"]
        z = y[300:3900]
        for j in range(3):
            cuts = np.flatnonzero(np.diff(np.r_[False, z[:, j] < 1e-6, False]))
            events = [(u, w) for u, w in cuts.reshape(-1, 2) if u > 0 and w < len(z)]
            long = [(u, w) for u, w in events if w - u >= 10]
            swept = [(u, w) for u, w in long if z[u, 3 + j] - z[w - 1, 3 + j] > 0.1]
            count = sum(((z[u:w, :3] > 0.001).sum(1) == 2).all() for u, w in swept)
            assert count == r["swaps"][j]
            if j == 1:
                evidence = [
                    len(events),
                    len(long),
                    len(swept),
                    max([0] + [z[u, 4] - z[w - 1, 4] for u, w in long]),
                ]
        rows.append(
            [
                rate,
                c[2],
                c[-1],
                c[0],
                1.2 if c[1] == 0 else 1.0,
                (v[:, 0] > rate).mean(),
                int(len(y) == 4060),
                int(r["ok"]),
                r["spin"],
                r["peak"],
                2 * (cnt < 2).sum(),
                *r["swaps"],
                *evidence,
            ]
        )
for rate in (0.0045, 0.009):
    x = np.array([r[5:] for r in rows[1:] if r[0] == rate])
    print(
        rate,
        "clip",
        x[:, 0].mean(),
        "full ok",
        x[:, 1:3].sum(0),
        "max",
        x[:, 3:5].max(0),
        "gap",
        sum(x[:, 5] > 0),
        "over",
        sum(x[:, 4] >= 6),
        "ms and events",
        x[:, 5:-1].sum(0),
        "max_return",
        x[:, -1].max(),
    )
with (D / "slew137.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
