"""New 26 mm starts. Shape substitutes for a material bit or complements it."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
a = json.loads((D / "../../geometry/shape141.json").read_text())
assert [k for k, _ in a] == [
    [s, 26, k, i, j]
    for s in (66, 88)
    for k in ("round", "mild")
    for i in range(8)
    for j in range(8)
]
vals = []
for key, arms in a:
    assert [p for p, z in arms] == [14, 0]
    for p, z in arms:
        ok, t, guard, spin, peak, pairs, n = z
        assert np.isfinite(z).all() and ok in (0, 1) and 1 <= t <= 20
        assert not ok or (
            n == 4060 and t == 20 and 360 <= spin <= 370 and peak < 6 and pairs >= 2
        )
        vals.append([ok, int(peak >= 6), int(pairs < 2)])
x = np.array(vals).reshape(2, 2, 8, 2, 4, 2, 3)
base, alt = x[..., 0, :], x[..., 1, :]
mild = np.arange(2)[None, :, None, None, None, None] == 1
high = np.arange(4)[None, None, None, None, :, None] >= 2
prior = np.where(mild, alt, base)
w = np.random.default_rng(143).multinomial(8, [1 / 8] * 8, 30000) / 8
with (D / "shape141.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "arm",
            "orders",
            "hits",
            "over",
            "gap",
            "vs_shape_pp",
            "lo",
            "hi",
            "net_pp",
            "s66",
            "s88",
            "mu11",
            "mu12",
            "round",
            "mild",
        ]
    )
    for tag, z, n in [
        ("original", base, 0),
        ("pose0", alt, 0),
        ("material", np.where(high, alt, base), 256),
        ("shape", prior, 0),
        ("both", np.where(mild | high, alt, base), 128),
    ]:
        y = z[..., 0]
        delta = y - prior[..., 0]
        draws = 100 * w @ delta.mean((0, 1, 3, 4))
        row = [
            tag,
            n,
            *z.sum((0, 1, 2, 3, 4)),
            100 * delta.mean(),
            *np.percentile(draws, [2.5, 97.5]),
            100 * delta.mean() - n / 256,
            *y.sum((1, 2, 3, 4)),
            *y.sum((0, 1, 2, 4)),
            *y.sum((0, 2, 3, 4)),
        ]
        writer.writerow(row)
        print(tag, np.round(row[1:], 3))
print(
    "gain by material",
    (np.where(mild | high, alt, base) - prior)[..., 0].sum((0, 1, 2)),
)
