"""Audit contact force aliasing at matched command intervals."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
raw = json.loads(gzip.decompress((D / "../../handoff/rate127.json.gz").read_bytes()))
assert [c for c, arms in raw] == [
    [28, j, 127028000 + j * 100 + k * 10 + i, 20, "cal", "predict", s]
    for j in (0, 3)
    for k, s in enumerate(("round", "hex"))
    for i in range(2)
]
rows = [
    [
        "seed",
        "shape",
        "mu",
        "integration_ms",
        "command_ms",
        "steps",
        "launch",
        "nominal_ok",
        "spin_deg",
        "sampled_peak",
        "native_peak",
        "sampled_gap",
        "native_gap",
        "native_gap_ms",
        "sampled_fail",
        "native_fail",
    ]
]
for c, arms in raw:
    assert [(sub, hold) for sub, hold, *_ in arms] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    for sub, hold, r, f in arms:
        a = np.asarray(f)
        assert (
            r["case"] == c and a.shape == (sub * r["steps"], 3) and np.isfinite(a).all()
        )
        b = a[sub - 1 :: sub]
        assert np.isclose(b.max(), r["peak"])
        t = r["launch"]
        assert r["min_pairs"] == (b[t:] > 0.001).sum(1).min()
        # Include from the same detected lift sample. No interpolated lift times.
        start = (t + 1) * sub - 1
        gaps = (a[start:] > 0.001).sum(1) < 2
        assert gaps[::sub].any() == (r["min_pairs"] < 2)
        sampled = int(gaps[::sub].any() or b.max() >= 6)
        native = int(gaps.any() or a.max() >= 6)
        assert sampled <= native and (sub == 2 or sampled == native)
        assert not r["ok"] or not sampled
        rows.append(
            [
                c[2],
                c[-1],
                1.2 if c[1] == 0 else 1.0,
                2 // sub,
                2 * hold,
                r["steps"],
                t,
                int(r["ok"]),
                r["spin"],
                b.max(),
                a.max(),
                int(gaps[::sub].any()),
                int(gaps.any()),
                int(gaps.sum()) * 2 // sub,
                sampled,
                native,
            ]
        )
with (D / "rate127.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
for dt in (2, 1):
    for cmd in (2, 4):
        a = np.array([r[5:] for r in rows[1:] if r[3:5] == [dt, cmd]])
        print(
            dt,
            cmd,
            "full,lift,ok,spin range,peak,violations",
            (a[:, 0] == 4060).sum(),
            (a[:, 1] > 0).sum(),
            a[:, 2].sum(),
            a[:, 3].min(),
            a[:, 3].max(),
            a[:, 5].max(),
            a[:, -2:].sum(0),
        )
