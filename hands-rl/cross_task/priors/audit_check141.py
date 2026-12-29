"""Freeze the no-reading hybrid and a selective pregrasp bit before the fresh panel."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
a = json.loads((D / "../../geometry/check141.json").read_text())
assert [k for k, _ in a] == [
    [s, d, k, i, j]
    for s in (22, 44)
    for d in (26, 30)
    for k in ("round", "mild")
    for i in range(8)
    for j in range(8)
]
ys = []
for (_, d, _, _, _), arms in a:
    assert [p for p, z in arms] == ([14, 0] if d == 26 else [1])
    for p, z in arms:
        ok, t, guard, spin, peak, pairs, n = z
        assert np.isfinite(z).all() and ok in (0, 1) and 1 <= t <= 20
        assert not ok or (
            n == 4060 and t == 20 and 360 <= spin <= 370 and peak < 6 and pairs >= 2
        )
    ys.append([arms[0][1][0], arms[-1][1][0]])
y = np.array(ys).reshape(2, 2, 2, 8, 2, 4, 2)
base, alt = y[..., 0], y[..., 1]
hi = np.broadcast_to(np.arange(4) >= 2, base.shape)
w = np.random.default_rng(142).multinomial(8, [1 / 8] * 8, (30000, 2)) / 8
print(
    "low high 26",
    [(base[:, 0, ..., k].sum(), alt[:, 0, ..., k].sum()) for k in range(4)],
)
print("30", base[:, 1].sum())
with (D / "check141.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "arm",
            "error",
            "orders",
            "expected_hits",
            "vs_hybrid_pp",
            "lo",
            "hi",
            "net_pp",
            "s22",
            "s44",
            "mu11",
            "mu12",
        ]
    )
    for arm in ("hybrid", "diameter", "selective", "uniform"):
        for error in (
            [0, 0.1, 0.2, 0.3, 0.5] if arm in ("selective", "uniform") else [0]
        ):
            q = np.where(hi, 1 - error, error)
            if arm == "uniform":
                q = q * 0.5
            if arm in ("hybrid", "diameter"):
                q = int(arm == "diameter")
            hits = base + q * (alt - base)
            diff = hits - base
            orders = 256 if arm in ("selective", "uniform") else 0
            draws = 50 * np.einsum("ndi,di->n", w, diff.mean((0, 2, 4, 5)))
            row = [
                arm,
                error,
                orders,
                hits.sum(),
                100 * diff.mean(),
                *np.percentile(draws, [2.5, 97.5]),
                100 * diff.mean() - orders / 512,
                *hits.sum((1, 2, 3, 4, 5)),
                *hits.sum((0, 1, 2, 3, 5)),
            ]
            writer.writerow(row)
            print(arm, np.round(row[1:], 3))
for shape in range(2):
    print(
        "by profile",
        shape,
        [
            (
                int(base[:, 0, shape, :, :, j].sum()),
                int(alt[:, 0, shape, :, :, j].sum()),
            )
            for j in range(4)
        ],
    )
for rule in [False, True]:
    z = [arms[int(rule and key[1] == 26 and key[-1] % 4 >= 2)][1] for key, arms in a]
    print(
        "select",
        rule,
        "force and support flags",
        sum(t[4] >= 6 for t in z),
        sum(t[5] < 2 for t in z),
    )
print(
    "rescues by shape and material",
    [
        (
            shape,
            j,
            sum(
                arms[1][1][0] - arms[0][1][0]
                for key, arms in a
                if key[1] == 26 and key[2] == shape and key[-1] == j
            ),
        )
        for shape in ("round", "mild")
        for j in (2, 3, 6, 7)
    ],
)
# Post hoc diagnostic. Keep independent confirmation separate from this subsequent analysis.
for label, base26, alt26 in [
    ("development", None, None),
    ("confirmation", base[:, 0], alt[:, 0]),
]:
    if label == "development":
        records = {}
        for file in ("range141", "verify141"):
            for key, arms in json.loads(
                (D / f"../../geometry/{file}.json").read_text()
            ):
                for arm in arms:
                    records[(*key, arm[0])] = arm[3][0]
        base26, alt26 = [
            np.array(
                [
                    records[s, 26, k, i, j, p]
                    for s in (55, 110)
                    for k in ("round", "mild")
                    for i in range(8)
                    for j in range(8)
                ]
            ).reshape(2, 2, 8, 2, 4)
            for p in (14, 0)
        ]
    print(
        label,
        "26mm original vs pose 0 by profile",
        base26.sum((0, 2, 3, 4)),
        alt26.sum((0, 2, 3, 4)),
    )
shape_prior = base.copy()
shape_prior[:, 0, 1] = alt[:, 0, 1]
print(
    "post hoc shape prior",
    shape_prior.sum(),
    "perfect vs shape",
    np.where(hi, alt, base).sum() - shape_prior.sum(),
)
