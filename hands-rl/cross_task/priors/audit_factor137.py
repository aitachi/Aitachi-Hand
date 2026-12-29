"""Offline decomposition of randomized-reset paired potential outcomes, common action bounds."""

import csv
import json
from itertools import permutations
from pathlib import Path

import numpy as np
from freeze137 import freeze

D = Path(__file__).resolve().parent
G = D / "../../geometry"
table = json.loads((G / "choices137.json").read_text())
assert table == freeze()
ds = (26, 28, 30)
ks = ("round", "fillet90")
a = json.loads((G / "factor137.json").read_text())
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
    assert len(out) == 4
    for count, runs in out:
        assert count == (1 + (prior != measured)) * (1 if j % 4 == 3 else 4)
        assert len(runs) == 8 and np.isfinite(runs).all()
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
            if prior == measured:
                assert runs[code] == runs[code ^ 4]
            if j % 4 == 3:
                assert runs[code] == runs[code & 4]
        ys.append([v[0] for v in runs])
y = np.array(ys).reshape(3, 2, 5, 2, 4, 4, 8)
print("actual trials", trials)
rng = np.random.default_rng(137)
w = rng.multinomial(5, [0.2] * 5, (30000, 3)) / 5
s = rng.multinomial(4, [0.25] * 4, 30000) / 4


def stats(z):
    t = np.einsum("dip,ndi,np->n", z.mean((1, 3)), w, s, optimize=True) / 3
    return [100 * z.mean(), *np.percentile(t * 100, [2.5, 97.5])]


rows = [
    [
        "mu",
        "code",
        "success",
        "cases",
        "pp",
        "lo",
        "hi",
        "wins",
        "losses",
        "s33",
        "s55",
        "s77",
        "s99",
    ]
]
parts = []
attr = [["mu", "channel", "pp", "lo", "hi"]]
for j, mu in enumerate((1.1, 1.2)):
    x = y[:, :, :, j]
    for code in range(8):
        z = x[..., code] - x[..., 0]
        rows.append(
            [
                mu,
                code,
                x[..., code].sum(),
                z.size,
                *stats(z),
                (z > 0).sum(),
                (z < 0).sum(),
                *z.sum((0, 1, 2, 3)),
            ]
        )
    contributions = {v: np.zeros_like(x[..., 0], float) for v in (1, 2, 4)}
    for order in permutations(contributions):
        cur = 0
        for v in order:
            contributions[v] += (x[..., cur + v] - x[..., cur]) / 6
            cur += v
    assert np.allclose(sum(contributions.values()), x[..., 7] - x[..., 0])
    parts.append(np.stack([contributions[v] for v in (4, 2, 1)]))
    for bit, label in ((4, "mount"), (2, "network_hint"), (1, "feedback_hint")):
        attr.append([mu, label, *stats(contributions[bit])])
    attr.append([mu, "joint_minus_mount", *stats(x[..., 7] - x[..., 4])])
    attr.append(
        [mu, "mount_x_online", *stats(x[..., 7] - x[..., 4] - x[..., 3] + x[..., 0])]
    )
for tag, v in (("factor137", rows), ("attribution137", attr)):
    with (D / (tag + ".csv")).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(v)

# Pair the two friction levels before resampling. Simultaneous absolute-error band.
diff = 100 * (parts[1] - parts[0])
means = diff.mean(axis=(1, 2, 3, 4, 5))
draws = np.einsum("bdip,ndi,np->nb", diff.mean((2, 4)), w, s, optimize=True) / 3
q = np.percentile(abs(draws - means).max(1), 95)
with (D / "interaction137.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        ["channel", "delta_pp", "sim_lo", "sim_hi", "s33", "s55", "s77", "s99"]
    )
    for j, name in enumerate(("mount", "network_hint", "feedback_hint")):
        writer.writerow(
            [name, means[j], means[j] - q, means[j] + q, *diff[j].mean((0, 1, 2, 3))]
        )
print(
    "joint contrast",
    stats(
        (y[:, :, :, 1, ..., 7] - y[:, :, :, 1, ..., 0])
        - (y[:, :, :, 0, ..., 7] - y[:, :, :, 0, ..., 0])
    ),
)
