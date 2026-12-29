"""Audit contact force aliasing at matched command intervals."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
raw = json.loads(gzip.decompress((D / "../../handoff/clock141.json.gz").read_bytes()))
assert [c for c, _ in raw] == [
    [d, j, 141000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", shape]
    for d in (26, 30)
    for j in (0, 3)
    for k, shape in enumerate(("round", "hex"))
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
        "mode",
        "gates",
    ]
]
for c, arms in raw:
    assert [r[:3] for r in arms] == [
        [s, h, m] for s in (1, 2) for h in (1, 2) for m in (0, 3)
    ]
    for sub, hold, mode, r, f, tape in arms:
        a = np.asarray(f)
        assert (
            r["case"] == c and a.shape == (sub * r["steps"], 3) and np.isfinite(a).all()
        )
        b = a[sub - 1 :: sub]
        assert np.isclose(b.max(), r["peak"])
        v = np.asarray(tape)
        assert v.shape == (len(b) - 300, 2) and np.isin(v, [0, 1]).all()
        hist = np.stack([b[296 + j : len(b) - 4 + j, [0, 2]] for j in range(4)], 1)
        gate = v[:, 1].astype(bool)
        assert np.all(~gate | (hist[:, -1].min(1) > 0.16))
        if mode:
            gate &= (hist.min((1, 2)) > 0.16) & (
                (2 * hist[:, -1] - hist[:, 0]).min(1) > 0.16
            )
        assert np.array_equal(gate, v[:, 0])
        t = r["launch"]
        assert t > 0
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
                mode,
                int(gate.sum()),
            ]
        )
with (D / "clock141.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
for dt in (2, 1):
    for cmd in (2, 4):
        for mode in (0, 3):
            z = np.array(
                [r[5:] for r in rows[1:] if r[3:5] == [dt, cmd] and r[-2] == mode]
            )
            assert len(z) == 16
            print(
                dt,
                cmd,
                mode,
                "full ok sampled_gap actual_gap ms over sampled_fail native_fail",
                (z[:, 0] == 4060).sum(),
                z[:, 2].sum(),
                *z[:, 6:9].sum(0),
                (z[:, 5] >= 6).sum(),
                *z[:, 9:11].sum(0),
            )
