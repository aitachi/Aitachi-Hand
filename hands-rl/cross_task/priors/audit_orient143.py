"""Check exact paired pre-contact hashes before comparing geometry and orientation."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
a = json.loads((D / "../../geometry/orient143.json").read_text())
models = [(0, 0)] + [(n, p) for n in (32, 64, 128) for p in (0, 0.5)]
assert [k for k, _ in a] == [[n, p, i] for n, p in models for i in range(6)]
marks = {}
data = []
for (n, p, i), rows in a:
    assert [r[:3] for r in rows] == [
        [s, j, k] for s in (33, 55) for j in range(12) for k in (14, 0)
    ]
    for s, j, k, h, ok, t, spin, peak, pairs in rows:
        assert len(h) == 64 and marks.setdefault((i, k), h) == h
        assert ok in (0, 1) and np.isfinite([t, spin, peak, pairs]).all()
        assert not ok or (t == 4060 and 360 <= spin <= 370 and peak < 6 and pairs >= 2)
        data.append([ok, int(peak >= 6), int(pairs < 2)])
assert len(set(marks.values())) == 12
y = np.array(data).reshape(7, 6, 2, 3, 4, 2, 3)
fixed = y[..., 1, :]
bit = fixed.copy()
bit[:, :, :, :, :3] = y[:, :, :, :, :3, 0, :]
d = 100 * (bit[..., 0] - fixed[..., 0]).mean((2, 3, 4))
# Half-facet effects and material utility versus pose 0.
v = np.concatenate([d, d[2::2] - d[1::2], d[:1] - d[1:].reshape(3, 2, 6).mean(1)])
w = np.random.default_rng(143).multinomial(6, [1 / 6] * 6, 30000) / 6
m = v.mean(1)
q = np.percentile(abs(w @ v.T - m).max(1), 95)
print("pre-grasp hashes", len(marks), "max error", q)
with (D / "orient143.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "sides",
            "phase",
            "pose14",
            "pose0",
            "bit",
            "pp",
            "lo",
            "hi",
            "force",
            "gap",
            "s33",
            "s55",
        ]
    )
    for j, (n, p) in enumerate(models):
        row = [
            n,
            p,
            y[j, ..., 0, 0].sum(),
            fixed[j, ..., 0].sum(),
            bit[j, ..., 0].sum(),
            m[j],
            m[j] - q,
            m[j] + q,
            *bit[j, ..., 1:].sum((0, 1, 2, 3)),
            *bit[j, ..., 0].sum((0, 2, 3)),
        ]
        writer.writerow(row)
        print(np.round(row, 2))
print("phase and cylinder vs mesh", m[7:])
with (D / "material143.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["sides", "phase", "mu", "rolling", "pose14", "pose0"])
    for j, (n, p) in enumerate(models):
        for k, mu in enumerate([1.16, 1.2, 1.22]):
            for l, rho in enumerate([2.3, 2.4, 2.5, 3.1]):
                writer.writerow([n, p, mu, rho, *y[j, :, :, k, l, :, 0].sum((0, 1))])

# Freeze the decision rule on previous independent starts and material grid.
with (D / "contour142.csv").open() as f:
    train = list(csv.DictReader(f))
with (D / "calibration143.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "sides",
            "phase",
            "prior_pose",
            "low_pose",
            "high_pose",
            "fixed_hits",
            "calibrated_hits",
            "cylinder_map_hits",
            "same_grid24_delta",
            "net_pp",
        ]
    )
    for j, (n, p) in enumerate(models):
        ref = [
            v
            for v in train
            if v["shape"] == {0: "round", 32: "32", 64: "polygon", 128: "128"}[n]
        ]
        assert len(ref) == 16

        def pick(group):
            assert group
            return int(sum(int(v["pose0"]) - int(v["pose14"]) for v in group) >= 0)

        fixed_idx = pick(ref)
        low = pick([v for v in ref if float(v["rho"]) < 2.6])
        high = pick([v for v in ref if float(v["rho"]) >= 2.6])
        z = y[j, ..., 0]
        prior = z[..., fixed_idx]
        policy = np.where(np.arange(4) < 3, z[..., low], z[..., high])
        row = [
            n,
            p,
            *[0 if v else 14 for v in (fixed_idx, low, high)],
            prior.sum(),
            policy.sum(),
            bit[j, ..., 0].sum(),
            (z[..., 1, 0] - z[..., 1, 1]).sum(),
            100 * (policy - prior).mean() - int(low != high),
        ]
        print(*row)
        writer.writerow(row)
