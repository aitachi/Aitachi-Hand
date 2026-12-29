"""Independent policies and starts. Record each contour separately."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
a = json.loads((D / "../../geometry/contour142.json").read_text())
a += json.loads((D / "../../geometry/mesh142.json").read_text())
a += json.loads((D / "../../geometry/sides142.json").read_text())
names = ["round", "mild", "fillet90", "polygon", 32, 128]
a.sort(key=lambda pair: (pair[0][0], names.index(pair[0][2]), pair[0][3], pair[0][4]))
mus = [1.16, 1.18, 1.20, 1.22]
rho = [2.4, 2.95, 3.05, 3.15]
assert [k for k, _ in a] == [
    [s, 26, k, i, j]
    for s in (22, 77)
    for k in names
    for i in range(6)
    for j in range(16)
]
ys = []
for key, arms in a:
    assert [p for p, z in arms] == [14, 0]
    for p, z in arms:
        ok, t, guard, spin, peak, pairs, n = z
        assert np.isfinite(z).all() and ok in (0, 1) and 1 <= t <= 20
        assert not ok or (
            n == 4060 and t == 20 and 360 <= spin <= 370 and peak < 6 and pairs >= 2
        )
        ys.append([ok, int(peak >= 6), int(pairs < 2)])
y = np.array(ys).reshape(2, 6, 6, 4, 4, 2, 3)
w = np.random.default_rng(145).multinomial(6, [1 / 6] * 6, 30000) / 6
with (D / "contour142.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["shape", "mu", "rho", "pose14", "pose0", "bit", "over", "gap"])
    for h, name in enumerate(names):
        b = y[:, h, :, :, :, 0, :]
        z = y[:, h, :, :, :, 1, :]
        bit = np.where(np.array(rho)[None, None, None, :, None] >= 2.6, z, b)
        for j, mu in enumerate(mus):
            for k, r in enumerate(rho):
                writer.writerow(
                    [
                        name,
                        mu,
                        r,
                        b[:, :, j, k, 0].sum(),
                        z[:, :, j, k, 0].sum(),
                        *bit[:, :, j, k, :].sum((0, 1)),
                    ]
                )
        print(name, "14 0 bit", *[t.sum((0, 1, 2, 3)) for t in (b, z, bit)])
        for t in (b, z):
            d = bit[..., 0] - t[..., 0]
            print(
                name,
                "gains",
                d.sum((0, 1, 2)),
                "pp",
                d.mean() * 100,
                np.percentile(100 * w @ d.mean((0, 2, 3)), [2.5, 97.5]),
            )
        print("bit", bit[..., 0].sum((0, 1)))

# Compare one bit to pose 0 in all four circular representations.
# Shared starts. Selective inference across other contrasts is not implied.
selected = y[:, [0, 4, 3, 5]]
gain = selected[..., 0, 0] - selected[..., 1, 0]
gain[:, :, :, :, 1:] = 0
g = 100 * gain.mean((0, 3, 4))
contrasts = np.r_[g, g[:1] - g[1:]]
draw = w @ contrasts.T
centres = contrasts.mean(1)
q = np.percentile(abs(draw - centres).max(1), 95)
with (D / "representation142.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["comparison", "pp", "sim_lo", "sim_hi"])
    for label, m in zip(
        [
            "cylinder",
            "32",
            "64",
            "128",
            "cylinder_minus_32",
            "cylinder_minus_64",
            "cylinder_minus_128",
        ],
        centres,
        strict=True,
    ):
        writer.writerow([label, m, m - q, m + q])
print(centres, q)
