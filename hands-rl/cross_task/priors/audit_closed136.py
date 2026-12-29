"""Audit the frozen offset on new diameters and verify every feedback command."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
data = json.loads(gzip.decompress((D / "../../handoff/closed136.json.gz").read_bytes()))
assert [c for c, _ in data] == [
    [d, j, 136000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s]
    for d in (26, 30)
    for j in (0, 3)
    for k, s in enumerate(("round", "hex"))
    for i in range(2)
]
with (D / "gap134.csv").open() as f:
    offset = round(float(next(csv.DictReader(f))["offset_mm"]), 8)
rows = [
    [
        "arm",
        "seed",
        "diam",
        "shape",
        "mu",
        "commands",
        "mae",
        "corrected_mae",
        "steps",
        "ok",
        "spin",
        "overload",
        "lost_pair",
        "missing_ms",
        "thumb",
        "index",
        "middle",
    ]
]
for c, arms in data:
    assert [a[0] for a in arms] == [None, 0.0, offset]
    for tag, (bias, r, commands, sample, forces) in zip(
        ("base", "raw", "corrected"), arms
    ):
        f = np.array(forces)
        assert f.shape == (r["steps"], 3) and r["case"] == c and r["launch"] > 0
        assert np.isclose(r["peak"], f.max())
        support = (f[r["launch"] :] > 1e-3).sum(1)
        assert support.min() == r["min_pairs"]
        assert np.allclose(f[:300], arms[0][-1][:300])
        z = np.array(sample)
        assert np.array_equal(z[:, 0], np.arange(300, min(3900, r["steps"]), 5))
        residual = z[:, 4:] - z[:, 1:4]
        assert np.isfinite(residual).all()
        if bias is None:
            assert not commands
        seen = set()
        for t, j, gap, phase, delta in commands:
            assert 300 <= t < min(3900, r["steps"]) and j in (0, 1)
            assert (t, j) not in seen and 0 < phase <= 1
            seen.add((t, j))
            assert min(np.delete(f[t - 1], j)) > 0.16
            assert np.isclose(delta, phase * np.clip(0.6 - gap + bias, 0, 0.8))
        rows.append(
            [
                tag,
                c[2],
                c[0],
                c[-1],
                1.2 if c[1] == 0 else 1.0,
                sum(cmd[-1] > 0 for cmd in commands),
                abs(residual).mean(),
                abs(residual - offset).mean(),
                r["steps"],
                int(r["ok"]),
                r["spin"],
                int(f.max() >= 6),
                int(support.min() < 2),
                2 * int((support < 2).sum()),
                *r["swaps"],
            ]
        )
for tag in ("base", "raw", "corrected"):
    v = np.array([r[5:] for r in rows if r[0] == tag])
    print(
        tag,
        "commands,MAEs,full,pass,maxspin,over,gaps,ms,swaps",
        v[:, 0].sum(),
        v[:, 1:3].mean(0),
        sum(v[:, 3] == 4060),
        v[:, 4].sum(),
        v[:, 5].max(),
        v[:, 6:].sum(0),
        "improved",
        sum(v[:, 2] < v[:, 1]),
    )
with (D / "closed136.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
