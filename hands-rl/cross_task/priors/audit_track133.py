"""Compare command and measured kinematics in the same scratch model, not engine contacts."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
a = json.loads(gzip.decompress((D / "../../handoff/track133.json.gz").read_bytes()))
assert [c for c, _ in a] == [
    [28, j, 133028000 + j * 100 + k * 10 + i, 20, "cal", "predict", s]
    for j in (0, 3)
    for k, s in enumerate(("round", "fillet90", "hex"))
    for i in range(2)
]
rows = [
    [
        "engine",
        "seed",
        "shape",
        "mu",
        "finger",
        "full",
        "ok",
        "swaps",
        "samples",
        "unloaded",
        "target_gap_mm",
        "actual_gap_mm",
        "xy_error_mm",
        "target_open",
        "actual_open",
        "spin",
    ]
]
for c, arms in a:
    assert len(arms) == 2
    for label, (r, raw) in zip(("MuJoCo", "Bullet"), arms):
        z = np.array(raw)
        assert (
            c == r["case"]
            and z.shape == (min(r["steps"], 3900) - 300, 3, 8)
            and np.isfinite(z).all()
        )
        for j, name in enumerate(("thumb", "index", "middle")):
            x = z[z[:, j, 0] > 0.9, j, :]
            assert len(x)
            rows.append(
                [
                    label,
                    c[2],
                    c[-1],
                    1.2 if c[1] == 0 else 1.0,
                    name,
                    int(r["steps"] == 4060),
                    int(r["ok"]),
                    r["swaps"][j],
                    len(x),
                    (x[:, 1] < 1e-6).mean(),
                    x[:, 4].mean(),
                    x[:, 7].mean(),
                    np.linalg.norm(x[:, 2:4] - x[:, 5:7], axis=1).mean(),
                    (x[:, 4] > 0).mean(),
                    (x[:, 7] > 0).mean(),
                    r["spin"],
                ]
            )
with (D / "track133.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
for name in ("MuJoCo", "Bullet"):
    z = np.array([r[5:] for r in rows[1:] if r[0] == name]).reshape(12, 3, -1)
    print(name, "full ok", z[:, 0, :2].sum(0), "swaps", z[:, :, 2].sum(0))
    print(np.round(z[:, :, 4:10].mean(0), 4))
    print("full only", np.round(z[z[:, 0, 0] == 1, :, 4:10].mean(0), 4))

# Independent queries every 10 ms. Fit on round at 1.2 only.
gap = json.loads((D / "../../handoff/gap134.json").read_text())
assert len(gap) == len(a)
samples = []
for (c, r, m, raw), (d, arms) in zip(gap, a):
    assert d == c and r == arms[1][0]
    v = np.array(raw)
    assert np.array_equal(v[:, 0], np.arange(300, min(3900, r["steps"]), 5))
    ref = np.array(arms[1][1])[::5]
    assert np.allclose(ref[:, :, 7], v[:, 4:7]) and np.allclose(
        ref[:, :, 1], v[:, 7:10]
    )
    assert np.allclose(ref[:, :, 0], v[:, 10:13])
    samples.append(v)
offset = np.median(np.concatenate([x[:, 4:7] - x[:, 1:4] for x in samples[:2]]))
rows = [
    [
        "seed",
        "shape",
        "mu",
        "finger",
        "split",
        "frames",
        "offset_mm",
        "mae_before",
        "mae_after",
        "agreement_before",
        "agreement_after",
        "loaded_fraction",
        "false_clear_before",
        "false_clear_after",
    ]
]
for (c, *_), v in zip(gap, samples):
    for j in range(3):
        actual = v[:, 1 + j]
        common = v[:, 4 + j]
        loaded = v[:, 7 + j] > 0.001
        assert loaded.any()
        rows.append(
            [
                c[2],
                c[-1],
                1.2 if c[1] == 0 else 1.0,
                j,
                "cal" if c[-1] == "round" and c[1] == 0 else "test",
                len(v),
                offset,
                abs(common - actual).mean(),
                abs(common - offset - actual).mean(),
                ((common <= 0) == (actual <= 0)).mean(),
                ((common <= offset) == (actual <= 0)).mean(),
                loaded.mean(),
                (common[loaded] > 0).mean(),
                (common[loaded] > offset).mean(),
            ]
        )
with (D / "gap134.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
test = np.array([r[6:] for r in rows[1:] if r[4] == "test"]).reshape(10, 3, -1).mean(1)
print(
    "offset MAE agreement and load",
    test.mean(0),
    "improved",
    sum(test[:, 1] > test[:, 2]),
)
