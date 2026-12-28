"""Rebuild validated release counts and decompose exclusions on native traces."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
data = json.loads(
    gzip.decompress((D / "../../handoff/release131.json.gz").read_bytes())
)
assert [c for c, _ in data] == [
    [28, j, 131028000 + j * 100 + k * 10 + i, 20, "cal", "predict", s]
    for j in (0, 3)
    for k, s in enumerate(("round", "fillet90", "hex"))
    for i in range(2)
]
rows = [
    [
        "engine",
        "seed",
        "shape",
        "mu",
        "joint",
        "steps",
        "bounded",
        "long",
        "swept",
        "valid",
        "wrapped_valid",
        "positive_mJ",
        "signed_mJ",
        "spin",
        "ok",
    ]
]
for c, arms in data:
    assert len(arms) == 2
    for engine, (r, raw) in zip(("MuJoCo", "Bullet"), arms):
        x = np.array(raw)
        assert r["case"] == c and x.shape == (r["steps"], 10) and np.isfinite(x).all()
        assert np.isclose(x[:, :3].max(), r["peak"]) and np.isclose(
            x[-1, 9] - x[299, 9], r["spin"]
        )
        z = x[300:3900]
        work = np.diff(x[299:3900, 9])[:, None] * np.pi / 180 * z[:, 3:6] * 1000
        assert np.allclose(work.clip(min=0).sum(0), r["positive_mJ"])
        for j in range(3):
            cuts = np.flatnonzero(np.diff(np.r_[False, z[:, j] < 1e-6, False]))
            events = [(a, b) for a, b in cuts.reshape(-1, 2) if a > 0 and b < len(z)]
            long = [(a, b) for a, b in events if b - a >= 10]

            def supported(a, b, z=z):
                return ((z[a:b, :3] > 0.001).sum(1) == 2).all()

            swept = [(a, b) for a, b in long if z[a, 6 + j] - z[b - 1, 6 + j] > 0.10]
            valid = sum(supported(a, b) for a, b in swept)
            phase = np.unwrap(z[:, 6 + j])
            wrapped = sum(
                supported(a, b) for a, b in long if phase[a] - phase[b - 1] > 0.10
            )
            assert valid == r["swaps"][j]
            rows.append(
                [
                    engine,
                    c[2],
                    c[-1],
                    1.2 if c[1] == 0 else 1.0,
                    j,
                    len(x),
                    len(events),
                    len(long),
                    len(swept),
                    valid,
                    wrapped,
                    work[:, j].clip(min=0).sum(),
                    work[:, j].sum(),
                    r["spin"],
                    int(r["ok"]),
                ]
            )
with (D / "release131.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
for name in ("MuJoCo", "Bullet"):
    v = np.array([r[5:] for r in rows[1:] if r[0] == name]).reshape(12, 3, -1)
    print(
        name,
        "full",
        sum(v[:, 0, 0] == 4060),
        "success",
        v[:, 0, -1].sum(),
        "max spin",
        v[:, 0, -2].max(),
        "negative work",
        sum(v[:, :, 7].sum(1) < 0),
    )
    print(
        v[:, :, 1:6].sum(0),
        "wrap discrepancies",
        np.count_nonzero(v[:, :, 4] != v[:, :, 5]),
    )
    print("missing finger", sum(v[:, :, 4].min(1) == 0))

# The default force override is shape-gated. Force it on in both intervention arms.
trial = json.loads((D / "../../handoff/clear132.json").read_text())
assert [c for c, _ in trial] == [c for c, _ in data]
controls = [
    [
        "seed",
        "profile",
        "clearance_mm",
        "adjust_calls",
        "thumb_commands",
        "index_commands",
        "full",
        "overload",
        "gap",
        "spin",
        "thumb",
        "index",
        "middle",
        "ok",
    ]
]
for (c, arms), (_, old) in zip(trial, data):
    assert [r[0] for r in arms] == [0, 1.2]
    for extra, n, ticks, r in arms:
        assert r["case"] == c and n == r["steps"] - 300
        assert (ticks[0] > 0 and ticks[1] > 0) == bool(extra)
        if not extra and c[-1] == "hex":
            assert r == old[1][0]
        controls.append(
            [
                c[2],
                c[-1],
                extra,
                n,
                *ticks[:2],
                int(r["steps"] == 4060),
                int(r["peak"] >= 6),
                int(r["min_pairs"] < 2),
                r["spin"],
                *r["swaps"],
                int(r["ok"]),
            ]
        )
with (D / "clear132.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(controls)
for extra in (0, 1.2):
    v = np.array([r[6:] for r in controls[1:] if r[2] == extra])
    print(extra, v.sum(0), "max spin", v[:, 3].max())
