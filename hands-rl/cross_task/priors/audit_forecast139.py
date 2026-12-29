"""Reconstruct stroke filtering, load safety and clipping for each closed-loop trial."""

import csv
import gzip
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
strong = "--margin" in sys.argv
name = "margin139" if strong else "forecast139"
levels = (0.75, -0.75) if strong else (0.0, 2.0, 0.75, -0.75)
floor = 0.6 if strong else 0.16
horizon = 4 if strong else 1
a = json.loads(gzip.decompress((D / f"../../handoff/{name}b.json.gz").read_bytes()))
assert [c for c, _ in a] == [
    [d, j, 139000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s]
    for d in (26, 30)
    for j in (0, 3)
    for k, s in enumerate(("round", "hex"))
    for i in range(2)
]
rows = [
    [
        "signed_mm_negative_forecast",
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
print("identical logged arms", sum(arms[-2][1:] == arms[-1][1:] for c, arms in a))
assert any(arms[-2][2] != arms[-1][2] for _, arms in a), "inactive forecast comparison"
vetoes = 0
for c, arms in a:
    assert [r[0] for r in arms] == list(levels)
    for rate, r, tape, x in arms:
        v = np.asarray(tape)
        y = np.asarray(x)
        assert (
            r["case"] == c
            and y.shape == (r["steps"], 6)
            and v.shape == (r["steps"] - 300, 4)
        )
        assert np.isfinite(v).all() and np.isfinite(y).all()
        assert np.allclose(v[:, 3], np.maximum(0, v[:, 2] - 0.0045))
        assert np.isin(v[:, 0], [0, 1]).all()
        assert np.all((v[:, 0] == 0) | (y[299:-1, [0, 2]].min(1) > floor))
        assert np.all((v[:, 1] >= 0) & (v[:, 1] <= abs(rate) * v[:, 0]))
        if rate == 0.75:
            for t in np.flatnonzero(v[:, 0]):
                f = y[296 + t : 300 + t, [0, 2]]
                vetoes += int(
                    f.min() <= floor
                    or ((horizon + 1) * f[-1] - horizon * f[0]).min() <= floor
                )
        if rate < 0:
            for t in np.flatnonzero(v[:, 0]):
                f = y[296 + t : 300 + t, [0, 2]]
                assert (
                    f.min() > floor
                    and ((horizon + 1) * f[-1] - horizon * f[0]).min() > floor
                )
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
assert vetoes > 0
print("static commands rejected by offline forecast", vetoes)
for rate in levels:
    x = np.array([r[5:20] for r in rows[1:] if r[0] == rate])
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
        x[:, 5:12].sum(0),
        "max_return",
        x[:, -3].max(),
        "gated",
        sum(x[:, -2] > 0),
        x[:, -1].max(),
    )
with (D / f"{name}.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)

risk = np.array([r[10] > 0 for r in rows[1:]]).reshape(16, len(levels))[:, -2:]
saved = int(sum(risk[:, 0] & ~risk[:, 1]))
lost = int(sum(~risk[:, 0] & risk[:, 1]))
n = saved + lost
print(
    "saved lost exact paired p",
    saved,
    lost,
    min(1, 2 * sum(comb(n, i) for i in range(min(saved, lost) + 1)) / 2**n),
)
