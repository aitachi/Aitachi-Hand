"""Verify the frozen constrained search on a disjoint physical grid."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
train, chosen, test = json.loads((D / "../../handoff/impedance.json").read_text())
assert len(train) == 43
rows = [["panel", "engine", "n", "drag_ratio_mae", "max_load_error", "load_failures"]]
for label, block in [("train", train), ("test", test)]:
    keys = [r[1:5] for r in block["bullet"]]
    if block == train:
        assert len(keys) == 32
        orig = np.array(keys)
    else:
        assert len(keys) == 144
        for u, v in zip(orig.T, np.array(keys).T):
            assert not set(u) & set(v)
    assert len(keys) == len(set(map(tuple, keys)))
    for name, records in block.items():
        assert all(r[0] == name for r in records) and keys == [r[1:5] for r in records]
        z = np.array([r[1:] for r in records])
        assert np.isfinite(z).all() and z[:, 4].min() > 0 and z[:, 5].min() > 0
        ratio = z[:, 5] / z[:, 4]
        err = abs(z[:, 4] / z[:, 1] - 1)
        if name == "bullet":
            ref = ratio
        row = [
            label,
            name,
            len(keys),
            abs(ratio - ref).mean(),
            err.max(),
            int(sum(err > 0.05)),
        ]
        rows.append(row)
        if label == "test" or name == chosen:
            print(row)
assert min((r for r in rows[2:44] if r[-1] == 0), key=lambda r: r[3])[1] == chosen
assert set(train) == {
    "bullet",
    *[
        f"elliptic_{a}_{b}"
        for a, b in product((4, 6, 8, 12, 16, 20), (1, 2, 5, 10, 25, 50, 100))
    ],
}
with (D / "impedance.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)


trans = json.loads((D / "../../handoff/transient.json").read_text())
baseline = [r for block in test.values() for r in block]
assert len(trans) == len(baseline)
for r, b in zip(trans, baseline):
    assert r[:5] == b[:5] and np.allclose(r[5][0], b[5:], atol=1e-12, rtol=0)
z = np.array([r[5] for r in trans]).reshape(4, 144, 6, 3)
assert np.isfinite(z).all() and z[..., 0].min() > 0
ratio = z[..., 1] / z[..., 0]
err = abs(z[..., 0] / np.array([k[1] for k in keys])[None, :, None] - 1)
for i, e in enumerate(test):
    print(
        e,
        abs(ratio[i] - ratio[0]).mean(0).round(5),
        err[i].max(0).round(5),
        (err[i] > 0.05).sum(0),
    )
