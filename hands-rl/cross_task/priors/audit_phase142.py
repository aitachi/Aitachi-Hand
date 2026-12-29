"""Audit contact force aliasing at matched command intervals."""

import csv
import gzip
import json
from math import comb
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
raw = json.loads(gzip.decompress((D / "../../handoff/phase142.json.gz").read_bytes()))
assert [c for c, _ in raw] == [
    [d, j, 142000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", shape]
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
        "phase",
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
    assert [r[:3] for r in arms] == [[2, h, m] for h in (-1, 0, 1) for m in (0, 3)]
    for sub, hold, mode, r, f, tape, frames in arms:
        assert frames == [
            i for i in range(r["steps"]) if i < 300 or hold == -1 or i % 2 == hold
        ]
        assert f[:600] == arms[0][4][:600]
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
                hold,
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
with (D / "phase142.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
for phase in (-1, 0, 1):
    for mode in (0, 3):
        z = np.array([r[5:] for r in rows[1:] if r[4] == phase and r[-2] == mode])
        assert len(z) == 16
        print(
            phase,
            mode,
            "full success sampled_gap actual_gap duration force sampled_any actual_any",
            (z[:, 0] == 4060).sum(),
            z[:, 2].sum(),
            *z[:, 6:9].sum(0),
            (z[:, 5] >= 6).sum(),
            *z[:, 9:11].sum(0),
        )

risk = np.array([r[12] for r in rows[1:]]).reshape(16, 3, 2)
for j in [1, 2]:
    d = risk[:, j, 1] - risk[:, 0, 1]
    n = np.count_nonzero(d)
    smaller = min((d > 0).sum(), (d < 0).sum())
    print(
        "slower vs fast paired",
        j,
        (d > 0).sum(),
        (d < 0).sum(),
        min(1, 2 * sum(comb(n, k) for k in range(smaller + 1)) / 2**n),
    )

# Count exposure only after the common warmup. Truncate every arm within case
# to the earliest termination, preserving all 1 ms substeps.
paired = []
for c, arms in raw:
    end = min(r[3]["steps"] for r in arms) * 2
    assert end > 600
    paired.append(
        [int(((np.array(r[4][600:end]) > 0.001).sum(1) < 2).any()) for r in arms]
    )
print("matched duration", np.sum(paired, 0))
print(
    "pre-existing gaps",
    sum(
        (
            (
                (np.array(a[0][4][(a[0][3]["launch"] + 1) * 2 - 1 : 600]) > 0.001).sum(
                    1
                )
                < 2
            ).any()
        )
        for c, a in raw
    ),
)
