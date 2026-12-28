"""Check legacy equality, activation probe, and any complete corrected pairs separately."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
old = json.loads(gzip.decompress((D / "control.json.gz").read_bytes()))
pairs = {(t, m, s): v for t, m, s, n, v in old}
assert len(old) == len(pairs) == 300
tasks = {
    "nav": 400000,
    "grasp": 500032,
    "graspseq": 800000,
    "hopper": 600000,
    "walker": 600000,
}
assert all(
    pairs[t, "sac_tr", s] == pairs[t, "sac", s]
    for t in tasks
    for s in (1201, 1202, 1203)
)
probe = json.loads((D / "probe_tr.json").read_text())
assert len(probe) == 10 and {(r[0], r[1]) for r in probe} == {
    (t, b) for t in tasks for b in (0.01, 0.001)
}
assert all(
    n == 1056 and 0 <= rejected <= backs <= n and 0 <= peak <= b
    for t, b, n, backs, rejected, peak in probe
)
for limit in (0.01, 0.001):
    print(limit, "backtracks", sum(row[3] for row in probe if row[1] == limit))
out = D / "fix118.json.gz"
if len(sys.argv) > 1:
    root = Path(sys.argv[1])
    new = []
    for p in sorted(root.glob("*/*.json")):
        r = json.loads(p.read_text())
        t, m, s = r[:3]
        summary = json.loads(
            (p.parent / "raw" / t / f"{m}_dense_s{s}.json").read_text()
        )
        assert [summary[k] for k in ("env", "algo", "seed", "total_steps")] == r[:4]
        new.append([r, summary["last_train_metrics"]])
elif out.exists():
    new = json.loads(gzip.decompress(out.read_bytes()))
else:
    new = []
data = {}
for (t, m, s, n, v), metrics in new:
    key = t, m, s
    assert t in tasks and m in ("sac", "sac_tr") and s in (1201, 1202, 1203)
    assert key not in data and n == tasks[t] and len(v) == 1
    assert np.isin(v[0]["ok"], [0, 1]).all()
    for z in v[0].values():
        assert np.shape(z) == (9, 64) and np.isfinite(z).all() and z[3] == z[8]
    assert metrics and np.isfinite(list(metrics.values())).all()
    if m == "sac_tr":
        assert metrics["tr_updates"] == (n // 64 - 62) * 16
        assert 0 <= metrics["tr_max_accepted"] <= 0.01
        assert (
            0
            <= metrics["tr_rejections"]
            <= metrics["tr_backtracks_total"]
            <= metrics["tr_updates"]
        )
    data[key] = v, metrics
print("corrected CPU jobs", len(data), "/30")
if len(sys.argv) > 1:
    if out.exists():
        for r, metrics in json.loads(gzip.decompress(out.read_bytes())):
            assert data[tuple(r[:3])] == (r[4], metrics)
    assert data
    out.write_bytes(
        gzip.compress(
            json.dumps(new, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
if len(data) == 30:
    rows = [
        [
            "task",
            "seed",
            "updates",
            "backtracks",
            "rejected",
            "peak",
            "native_sac",
            "native_tr",
            "prior_sac",
            "prior_tr",
            "identical",
        ]
    ]
    for t in tasks:
        for s in (1201, 1202, 1203):
            a, _ = data[t, "sac", s]
            b, z = data[t, "sac_tr", s]
            rows.append(
                [
                    t,
                    s,
                    *[
                        z[k]
                        for k in (
                            "tr_updates",
                            "tr_backtracks_total",
                            "tr_rejections",
                            "tr_max_accepted",
                        )
                    ],
                    *[np.mean(v[0]["ok"][i]) * 100 for i in (8, 1) for v in (a, b)],
                    int(a == b),
                ]
            )
    with (D / "fix118.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
