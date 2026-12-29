"""Reconstruct stroke filtering, load safety and clipping for each closed-loop trial."""

import csv
import gzip
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
thin = "--thin" in sys.argv
name = "thin140" if thin else "support140"
levels = (1, 2, 3) if thin else (-1, 0, 1, 2, 3)
a = json.loads(gzip.decompress((D / f"../../handoff/{name}.json.gz").read_bytes()))
assert [c for c, _ in a] == [
    [d, j, 140000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s]
    for d in (26, 30)
    for j in (0, 3)
    for k, s in enumerate(("round", "hex"))
    for i in range(2)
]
rows = [
    [
        "switches",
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
        "gate_frames",
        "peak_command_mm",
        "first_missing_after_gate_ms",
        "missing_on_gate_frames",
    ]
]
for c, arms in a:
    assert [r[0] for r in arms] == list(levels)
    for rate, r, tape, x in arms:
        raw = np.asarray(tape)
        candidate = raw[:, 1]
        v = raw[:, [0, -3, -2, -1]]
        y = np.asarray(x)
        assert (
            r["case"] == c
            and y.shape == (r["steps"], 6)
            and v.shape == (r["steps"] - 300, 4)
        )
        assert np.isfinite(v).all() and np.isfinite(y).all()
        assert np.allclose(v[:, 3], np.maximum(0, v[:, 2] - 0.0045))
        assert np.isin(candidate, [0, 1]).all()
        hist = np.stack([y[296 + j : len(y) - 4 + j, [0, 2]] for j in range(4)], 1)
        assert np.all((candidate == 0) | (hist[:, -1].min(1) > 0.16))
        expected = candidate.astype(bool)
        if thin:
            draw = np.random.default_rng(c[2] + rate * 1000000).random(len(v))
            assert np.array_equal(raw[:, 2], draw)
            expected &= draw < 4003 / 4706
        elif max(0, rate) & 1:
            expected &= hist.min((1, 2)) > 0.16
        if not thin and max(0, rate) & 2:
            expected &= (2 * hist[:, -1] - hist[:, 0]).min(1) > 0.16
        assert np.array_equal(expected, v[:, 0])
        assert np.all((v[:, 1] >= 0) & (v[:, 1] <= 0.75 * expected))
        assert np.array_equal(v[:, 1] > 0, expected & (rate >= 0))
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
        missing = np.flatnonzero(cnt < 2) + r["launch"]
        start = 300 + np.flatnonzero(v[:, 0])[0] if v[:, 0].any() else None
        rows.append(
            [
                rate,
                c[2],
                c[-1],
                c[0],
                1.2 if c[1] == 0 else 1.0,
                (v[:, 2] > 0.0045).mean(),
                int(len(y) == 4060),
                int(r["ok"]),
                r["spin"],
                r["peak"],
                2 * (cnt < 2).sum(),
                *r["swaps"],
                *evidence,
                int(v[:, 0].sum()),
                v[:, 1].max(),
                2 * int(missing[0] - start)
                if len(missing) and start is not None
                else "",
                int(v[missing - 300, 0].sum()),
            ]
        )

with (D / f"{name}.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
risk = np.array([r[10] > 0 for r in rows[1:]]).reshape(16, len(levels))
for code in levels:
    group = np.array([r[5:20] for r in rows[1:] if r[0] == code])
    print(
        code,
        "loss cases",
        risk[:, levels.index(code)].sum(),
        "full success ms bounded long swaps gates",
        group[:, [1, 2, 5, 9, 10, 7, 13]].sum(0),
        "peak",
        group[:, 4].max(),
    )
if thin:
    sys.exit(0)
for first, second in [(0, 3), (0, 1), (0, 2), (1, 3), (2, 3)]:
    early, late = risk[:, first + 1], risk[:, second + 1]
    saved, lost = int(sum(early & ~late)), int(sum(late & ~early))
    n = saved + lost
    print(
        first,
        second,
        saved,
        lost,
        min(1, 2 * sum(comb(n, i) for i in range(min(saved, lost) + 1)) / 2**n),
    )
