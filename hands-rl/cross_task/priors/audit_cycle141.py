"""Independent holdout. No endpoint comparison before all 24 validated jobs arrive."""

import csv
import gzip
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
file = D / "cycle141.json.gz"
seeds = range(2111, 2117)
rates = ("full", "half")
methods = ("sac", "sac_tr")


def check(records):
    data = {}
    for level, lr, a, metrics in records:
        t, m, s, n, v = a
        assert (
            level in rates
            and t == "graspseq"
            and m in methods
            and s in seeds
            and n == 800000
        )
        assert lr == [0.0003 if level == "full" else 0.00015, 0.0003, 0.0003]
        assert len(v) == 1 and np.isin(v[0]["ok"], [0, 1]).all()
        assert metrics and np.isfinite(list(metrics.values())).all()
        for z in v[0].values():
            assert np.shape(z) == (9, 64) and np.isfinite(z).all() and z[3] == z[8]
        if m == "sac_tr":
            assert metrics["tr_updates"] == (n // 64 - 62) * 16
            assert 0 <= metrics["tr_max_accepted"] <= 0.01
            assert (
                0
                <= metrics["tr_rejections"]
                <= metrics["tr_backtracks_total"]
                <= metrics["tr_updates"]
            )
        key = (s, level, m)
        assert key not in data
        data[key] = [level, lr, a, metrics]
    return data


old = check(json.loads(gzip.decompress(file.read_bytes()))) if file.exists() else {}
if len(sys.argv) > 1:
    records = []
    for f in sorted(Path(sys.argv[1]).glob("*/*/*.json")):
        a = json.loads(f.read_text())
        t, m, s, n, v = a
        raw = json.loads((f.parent / "raw" / t / f"{m}_dense_s{s}.json").read_text())
        assert [raw[k] for k in ("env", "algo", "seed", "total_steps")] == a[:4]
        records.append(
            [
                f.parent.parent.name,
                json.loads(f.with_suffix(".rates").read_text()),
                a,
                raw["last_train_metrics"],
            ]
        )
    data = check(records)
    assert data and all(data[k] == v for k, v in old.items())
    file.write_bytes(
        gzip.compress(
            json.dumps(records, allow_nan=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
else:
    data = old
print("verified", len(data), "/24")
if len(data) == 24:
    a = 100 * np.array(
        [
            [
                [np.mean(data[s, r, m][2][-1][0]["ok"][8]) for m in methods]
                for r in rates
            ]
            for s in seeds
        ]
    )
    d = a[:, :, 1] - a[:, :, 0]
    z = d[:, 1] - d[:, 0]
    flips = np.array(list(product([-1, 1], repeat=6))) @ z
    p = np.mean(abs(flips) >= abs(z.sum()) - 1e-10)
    print("interaction pp", z.mean(), "two-sided flip", p)
    with (D / "cycle141.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["seed", "full_sac", "full_tr", "half_sac", "half_tr", "interaction_pp"]
        )
        for s, x, e in zip(seeds, a, z, strict=True):
            w.writerow([s, *x.ravel(), e])
