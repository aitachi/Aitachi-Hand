"""Enumerate disjoint calibration and evaluation starts and transfer to the other actor."""

import csv
import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
raw = json.loads((D / "../../geometry/orient143.json").read_text())
models = [(0, 0)] + [(n, p) for n in (32, 64, 128) for p in (0, 0.5)]
assert [k for k, _ in raw] == [[n, p, i] for n, p in models for i in range(6)]
assert all(
    [x[:3] for x in rows]
    == [[s, j, k] for s in (33, 55) for j in range(12) for k in (14, 0)]
    for _, rows in raw
)
y = np.array([[x[4] for x in rows] for _, rows in raw]).reshape(7, 6, 2, 3, 4, 2)
# Per-start probability of success conditional on each rolling band.
z = y.mean(3)
z = np.stack([z[:, :, :, :3].mean(3), z[:, :, :, 3]], 3)
with (D / "budget144.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "sides",
            "phase",
            "starts",
            "calibration_trials",
            "low_share",
            "test_policy",
            "splits",
            "fixed",
            "measured",
            "read_rate",
            "delta_pp",
            "min_pp",
            "max_pp",
        ]
    )
    for j, m in enumerate(models):
        for n in [1, 2, 3, 4, 5]:
            for share in [0.1, 0.25, 0.5, 0.75, 0.9]:
                weights = np.array([share, 1 - share])
                for actor in [0, 1]:
                    rows = []
                    for group in combinations(range(6), n):
                        train = z[j, list(group), 1 - actor].mean(0)
                        test = z[j, sorted(set(range(6)) - set(group)), actor].mean(0)
                        fixed = int(weights @ (train[:, 1] - train[:, 0]) >= -1e-12)
                        picks = (train[:, 1] >= train[:, 0] - 1e-12).astype(int)
                        base = weights @ test[:, fixed]
                        score = weights @ test[np.arange(2), picks]
                        read = int(picks[0] != picks[1])
                        assert read or abs(base - score) < 1e-10
                        rows.append([base, score, read, 100 * (score - base)])
                    a = np.array(rows)
                    w.writerow(
                        [
                            *m,
                            n,
                            24 * n,
                            share,
                            [33, 55][actor],
                            len(rows),
                            *a.mean(0),
                            a[:, 3].min(),
                            a[:, 3].max(),
                        ]
                    )
                    if j == 0 and actor == 1 and n in (1, 5):
                        print(n, share, a.mean(0).round(3))
raw = json.loads(gzip.decompress((D / "../../handoff/servo143.json.gz").read_bytes()))
with (D / "blind144.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "seed",
            "refresh",
            "gain",
            "samples",
            "loss_ms",
            "longest_ms",
            "stride_ms",
            "offset_ms",
            "miss",
            "hidden_ms",
        ]
    )
    for c, arms in raw:
        for sub, hold, mode, r, forces, *tail in arms:
            assert sub == 2 and r["launch"] > 0
            gap = (np.array(forces)[2 * r["launch"] + 1 :] > 0.001).sum(1) < 2
            assert gap[::2].any() == (r["min_pairs"] < 2)
            edges = np.diff(np.r_[0, gap.astype(int), 0])
            lo, hi = np.where(edges == 1)[0], np.where(edges == -1)[0]
            for stride in (1, 2, 4, 8, 16):
                for offset in range(stride):
                    hidden = sum(
                        b - a for a, b in zip(lo, hi) if a + (offset - a) % stride >= b
                    )
                    miss = int(gap.any() and not gap[offset::stride].any())
                    assert not miss or hidden == gap.sum()
                    w.writerow(
                        [
                            c[2],
                            hold,
                            tail[2],
                            len(gap),
                            gap.sum(),
                            max(hi - lo, default=0),
                            stride,
                            offset,
                            miss,
                            hidden,
                        ]
                    )
