"""Matched release diagnostics. No events or settings are counted as independent starts."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
archive = D / "../../handoff"
z = json.loads((archive / "components.json").read_text())
old = json.loads((archive / "release.json").read_text())
assert len(z) == len({tuple(o[0]) for o, t, p in z}) == 72
assert all(a[:2] == b for a, b in zip(z[:36], old))
summary = [
    [
        "panel",
        "setting",
        "n",
        "MJ_normal_mean",
        "MJ_shear_mean",
        "Bullet_normal_mean",
        "Bullet_shear_mean",
        "net_gap_mean",
        "gap_low",
        "gap_high",
        "positive_gap_count",
    ]
]
for k, panel in enumerate([z[:36], z[36:]]):
    print("passes", np.sum([[r["ok"] for r in o[1:]] for o, t, p in panel], 0))
    for o, t, p in panel:
        for a, b in zip(t, p):
            if a[1] is None:
                assert b is None
            else:
                assert abs(sum(b) - a[4][0]) < 1e-12
    for j in range(1, 5):
        x = (
            np.array(
                [
                    p[0] + p[j]
                    for o, t, p in panel
                    if p[0] and p[j] and t[0][2] == t[j][2]
                ]
            )
            * 1e6
        )
        gap = x[:, :2].sum(1) - x[:, 2:].sum(1)
        ci = np.percentile(
            np.random.default_rng(113).choice(gap, size=(50000, len(gap))).mean(1),
            [2.5, 97.5],
        )
        row = [k, j, len(x), *x.mean(0), gap.mean(), *ci, int((gap > 0).sum())]
        print(np.round(row, 2))
        summary.append(row)
with (D / "components.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(summary)

for block in [z[:36], z[36:]]:
    common = (
        np.asarray(
            [
                p
                for o, t, p in block
                if all(a is not None for a in p) and len({v[2] for v in t}) == 1
            ]
        )
        * 1e6
    )
    assert len(common) > 0
    print("common", len(common), common.mean(0).round(1))
sign = json.loads((archive / "sign.json").read_text())
assert len(sign) == 8 and all(v < 1e-8 and w > 0 for _, v, w in sign)
