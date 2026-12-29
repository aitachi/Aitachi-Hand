"""Offline decomposition of randomized-reset paired potential outcomes, common action bounds."""

import csv
import json
from pathlib import Path

import numpy as np
from freeze137 import freeze

D = Path(__file__).resolve().parent
G = D / "../../geometry"
table = json.loads((G / "choices137.json").read_text())
assert table == freeze()
ds = (26, 28, 30)
ks = ("round", "fillet90")
a = json.loads((G / "window138.json").read_text())
assert [k for k, *_ in a] == [
    [d, k, i, j] for d in ds for k in ks for i in range(5) for j in range(8)
]
trials = 0
ys = []
for (d, k, i, j), prior, measured, out in a:
    u, h = ds.index(d), ks.index(k)
    poses = ({26: 14, 28: 23, 30: 21}[d], 0, 1)
    assert (
        prior == poses[table["prior"][u][h]]
        and measured == poses[table["measured"][u][h][[0, 1, 2, 2][j % 4]]]
    )
    assert len(out) == 2
    for count, runs in out:
        assert count == [6, 5, 6, 3][j % 4]
        assert len(runs) == 6 and np.isfinite(runs).all()
        trials += count
        for code, (ok, t, steps, spin, peak, pairs) in enumerate(runs):
            assert ok in (0, 1) and 1 <= t <= 20
            assert not ok or (
                steps == 4060
                and t == 20
                and 360 <= spin <= 370
                and peak < 6
                and pairs >= 2
            )
            if (j % 4 == 3 and code in (1, 2, 3)) or (j % 4 == 1 and code == 4):
                assert runs[code] == runs[0]
        ys.append([v[0] for v in runs])

# Condition on both models. Resample shared reset IDs within diameter.
y = np.array(ys).reshape(3, 2, 5, 2, 4, 2, 6)
w = np.random.default_rng(138).multinomial(5, [0.2] * 5, (30000, 3)) / 5
labels = ["fixed", "early", "late", "both", "permuted", "midpoint"]
pairs = [(1, 0), (2, 0), (3, 0), (1, 2), (3, 4), (3, 5), (5, 0)]
diff = np.stack([y[..., a] - y[..., b] for a, b in pairs])


def summary(x):
    return x.mean(axis=(2, 5, 6)) * 100


z = summary(diff).transpose(0, 1, 3, 2)
z = np.concatenate([z, (z[:, :, 1] - z[:, :, 0])[:, :, None]], 2)
means = z.mean((1, 3))
draw = np.einsum("bdmi,ndi->nbm", z, w, optimize=True) / 3
q = np.percentile(np.abs(draw - means).max((1, 2)), 95)
print("max error", q, "successes", y.sum((0, 1, 2, 4, 5)))
with (D / "window138.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        ["mu", "arm", "reference", "pp", "sim_lo", "sim_hi", "seed88", "seed110"]
    )
    for j, mu in enumerate([1.1, 1.2, "interaction"]):
        for i, (a, b) in enumerate(pairs):
            m = means[i, j]
            byseed = diff[i].mean((0, 1, 2, 4)) * 100
            vals = byseed[j] if j < 2 else byseed[1] - byseed[0]
            assert np.isclose(vals.mean(), m)
            writer.writerow([mu, labels[a], labels[b], m, m - q, m + q, *vals])
            print(mu, labels[a], labels[b], np.round([m, *vals], 2))
