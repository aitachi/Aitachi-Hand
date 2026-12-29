"""Use archived counters only for activation. Full-budget comparisons require all pairs."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
budgets = {
    "nav": 400000,
    "grasp": 500032,
    "graspseq": 800000,
    "hopper": 600000,
    "walker": 600000,
}
limits = {"tight": 0.001, "default": 0.01}
holdout = "--holdout" in sys.argv
if holdout:
    sys.argv.remove("--holdout")
seeds = range(2011, 2017) if holdout else range(1911, 1914)
name = "hold137" if holdout else "low121"
root = D / (name + ".json.gz")
checkpoint = {}
next_check = {}
for line in (D / "updates121.txt").read_text().splitlines():
    mark, task, seed, arm, step, n = line.split()
    assert (
        mark == "UPDATE"
        and seed == "1911"
        and int(step) in (4096, 8192)
        and 0 <= int(n) <= int(step)
    )
    target = checkpoint if int(step) == 4096 else next_check
    assert (task, arm) not in target
    target[task, arm] = int(n)
assert set(checkpoint) == {(t, m) for t in budgets for m in limits}
assert all(n >= checkpoint[k] for k, n in next_check.items())
print(checkpoint, next_check)
if len(sys.argv) > 1:
    records = []
    for path in sorted(Path(sys.argv[1]).glob("*/*/*.json")):
        a = json.loads(path.read_text())
        t, m, s, n, v = a
        meta = json.loads(
            (path.parent / "raw" / t / f"{m}_dense_s{s}.json").read_text()
        )
        assert [meta[k] for k in ("env", "algo", "seed", "total_steps")] == a[:4]
        records.append([path.parent.parent.name, a, meta["last_train_metrics"]])
    assert records
else:
    records = json.loads(gzip.decompress(root.read_bytes())) if root.exists() else []
data = {}
for tag, a, metrics in records:
    t, m, s, n, v = a
    key = t, s, tag
    assert key not in data and s in seeds and m == "sac_tr" and budgets[t] == n
    assert len(v) == 1 and np.isin(v[0]["ok"], [0, 1]).all()
    for z in v[0].values():
        assert np.shape(z) == (9, 64) and z[3] == z[8] and np.isfinite(z).all()
    assert np.isfinite(list(metrics.values())).all()
    assert metrics["tr_updates"] == (n // 64 - 62) * 16
    assert 0 <= metrics["tr_max_accepted"] <= limits[tag]
    assert (
        0
        <= metrics["tr_rejections"]
        <= metrics["tr_backtracks_total"]
        <= metrics["tr_updates"]
    )
    if s == 1911:
        assert metrics["tr_backtracks_total"] >= next_check.get(
            (t, tag), checkpoint[t, tag]
        )
    data[key] = [tag, a, metrics]
print("full records", len(data))
if len(sys.argv) > 1:
    if root.exists():
        for record in json.loads(gzip.decompress(root.read_bytes())):
            tag, a, _ = record
            assert data[a[0], a[2], tag] == record
    root.write_bytes(
        gzip.compress(
            json.dumps(records, allow_nan=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
if len(data) == len(seeds) * len(limits) * len(budgets):
    with (D / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "task",
                "seed",
                "budget",
                "updates",
                "backtracks",
                "rejects",
                "max_kl",
                "native",
                "prior",
                "reversed_prior",
            ]
        )
        for (t, s, tag), (_, a, metrics) in sorted(data.items()):
            w.writerow(
                [
                    t,
                    s,
                    limits[tag],
                    *[
                        metrics[k]
                        for k in (
                            "tr_updates",
                            "tr_backtracks_total",
                            "tr_rejections",
                            "tr_max_accepted",
                        )
                    ],
                    *[100 * np.mean(a[-1][0]["ok"][i]) for i in (8, 1, 7)],
                ]
            )
