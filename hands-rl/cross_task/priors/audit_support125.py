"""Averaging is a diagnostic only. Never rescore success using mean force."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
raw = json.loads(gzip.decompress((D / "../../handoff/support125.json.gz").read_bytes()))
assert [c for c, v in raw] == [
    [d, j, 125000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s]
    for d in (26, 28, 30)
    for j in (0, 3)
    for k, s in enumerate(("round", "fillet90", "hex"))
    for i in range(2)
]


def windows(x, n):
    if len(x) < n:
        return np.array([x.mean()])
    z = np.r_[0.0, x.cumsum()]
    return (z[n:] - z[:-n]) / n


def gap(x):
    m = np.flatnonzero(np.diff(np.r_[False, x, False]))
    return int(max(m[1::2] - m[::2], default=0))


rows = [
    [
        "engine",
        "diameter",
        "friction_id",
        "shape",
        "seed",
        "steps",
        "launch",
        "strict",
        "peak",
        "longest_support_gap_ms",
        "missing_support_ms",
        "instant_overload",
        "instant_gap",
        "overload80",
        "gap80",
        "overload480",
        "gap480",
        "spin_deg",
    ]
]
for c, arms in raw:
    assert len(arms) == 2
    for name, (r, f) in zip(("MuJoCo", "Bullet"), arms):
        assert r["case"] == c
        a = np.array(f)
        assert a.shape == (r["steps"], 3) and np.isfinite(a).all()
        assert abs(a.max() - r["peak"]) < 1e-8
        start = r["launch"]
        force = np.sort(a[start:], axis=1)[:, 1]
        assert r["min_pairs"] == int(np.min((a[start:] > 0.001).sum(1)))
        peak = a.max(1)
        bad = force <= 0.001
        assert not r["ok"] or (start > 0 and not bad.any() and max(peak) < 6)
        flags = [
            int(v)
            for n in (1, 40, 240)
            for v in (windows(peak, n).max() >= 6, windows(force, n).min() <= 0.001)
        ]
        assert flags[:2] == [int(peak.max() >= 6), int(bad.any())]
        rows.append(
            [
                name,
                c[0],
                c[1],
                c[-1],
                c[2],
                len(a),
                start,
                int(r["ok"]),
                peak.max(),
                gap(bad) * 2,
                int(bad.sum()) * 2,
                *flags,
                r["spin"],
            ]
        )
for name in ("MuJoCo", "Bullet"):
    data = np.array([r[5:-1] for r in rows[1:] if r[0] == name])
    full = [r for r in rows[1:] if r[0] == name and r[5] == 4060]
    print(
        name,
        "full, force pass, max spin",
        len(full),
        sum(not any(r[11:13]) for r in full),
        max(r[-1] for r in full),
    )
    valid = data[:, 1] > 0
    print(
        name,
        "launched",
        valid.sum(),
        "strict",
        data[:, 2].sum(),
        "overload@2,80,480",
        data[:, 6::2].sum(0),
        "support gaps",
        data[valid, 7::2].sum(0),
        "gap max ms",
        data[valid, 4].max(initial=0),
    )
    for i in (6, 8, 10):
        print("joint violations on launched", int(data[valid, i : i + 2].max(1).sum()))
with (D / "support125.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
