"""Decompose changes with one trained actor per host and reciprocal evaluation."""

import csv
import gzip
import io
import json
import tarfile
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
labels = [f"{s}_{t}" for s in (2211, 2212, 2311, 2312) for t in ("tight", "default")]
legacy = json.loads(gzip.decompress((D / "active142.json.gz").read_bytes()))
params = {}
data = {}
for host in (2, 3):
    with tarfile.open(D / f"actors143_{host}.tgz") as archive:
        stats = dict(json.load(archive.extractfile("stats.json")))
        assert sorted(stats) == sorted(labels)
        for k in labels:
            z = stats[k]
            assert z["tr_updates"] == 1056 and 0 <= z["tr_max_accepted"] <= (
                0.001 if k.endswith("tight") else 0.01
            )
            with np.load(
                io.BytesIO(archive.extractfile(k + ".npz").read()), allow_pickle=False
            ) as w:
                params[host, k] = np.concatenate(
                    [w[t].ravel() for t in sorted(w.files)]
                )
                assert np.isfinite(params[host, k]).all()
    rows = json.loads((D / f"eval143_{host}.json").read_text())
    assert len(rows) == 16
    for label, source, v in rows:
        train = host if source == "local" else 5 - host
        assert source in ("local", "other") and (label, train, host) not in data
        for z in v.values():
            assert np.shape(z) == (9, 64) and z[3] == z[8] and np.isfinite(z).all()
        assert np.isin(v["ok"], [0, 1]).all()
        data[label, train, host] = v
    for (t, s, r), a, metrics in legacy[host - 2][2]:
        if t == "walker":
            assert a[4][0] == data[f"{s}_tight", host, host]
with (D / "cross143.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "weight_l2",
            "h22",
            "h23",
            "h32",
            "h33",
            "same_host_paths",
            "eval_diff_2",
            "eval_diff_3",
            "train_diff_2",
            "train_diff_3",
            "eval_outcome_max2",
            "eval_outcome_max3",
        ]
    )
    for k in labels:
        a, b, c, d = [data[k, t, h] for t in (2, 3) for h in (2, 3)]

        def diff(x, y):
            return int(np.count_nonzero(np.array(x["ok"][8]) != y["ok"][8]))

        def dev(x, y):
            return np.max(abs(np.array(x["outcome"][8]) - y["outcome"][8]))

        row = [
            k,
            float(np.linalg.norm(params[2, k] - params[3, k])),
            *[int(sum(x["ok"][8])) for x in (a, b, c, d)],
            diff(a, d),
            diff(a, b),
            diff(c, d),
            diff(a, c),
            diff(b, d),
            dev(a, b),
            dev(c, d),
        ]
        print(k, np.round(row[1:], 6))
        writer.writerow(row)

for idx in (0, 1, 2, 4, 5, 6, 7, 8):
    diag = paired_eval = paired_train = 0
    for k in labels:
        a, b, c, d = [
            np.array(data[k, t, h]["ok"][idx]) for t in (2, 3) for h in (2, 3)
        ]
        diag += int(sum(a != d))
        paired_eval += int(sum(a != b) + sum(c != d))
        paired_train += int(sum(a != c) + sum(b != d))
    print(idx, diag, paired_eval, paired_train)
