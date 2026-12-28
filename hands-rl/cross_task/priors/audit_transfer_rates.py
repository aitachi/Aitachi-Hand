"""Cross-host repetition of identical seed pairs. Each host is a separate block."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
dest = D / "rate117.json.gz"
tasks = {"nav": 25, "grasp": 31, "hopper": 37, "walker": 37, "graspseq": 49}
if len(sys.argv) > 1:
    assert len(sys.argv) == 3
    blocks = [
        [
            [json.loads(p.read_text()), json.loads(p.with_suffix(".trace").read_text())]
            for p in sorted(Path(folder).glob("*/*.json"))
        ]
        for folder in sys.argv[1:]
    ]
else:
    blocks = json.loads(gzip.decompress(dest.read_bytes()))
assert len(blocks) == 2
data = {}
for host, block in enumerate(blocks):
    assert len(block) == 20
    for (task, m, s, n, v), trace in block:
        key = host, task, m, s
        assert key not in data
        assert len(v) == 1 and len(trace) == tasks[task] and n == len(trace) * 16384
        assert np.shape(trace) == (len(trace), 2) and np.isfinite(trace).all()
        assert np.isin(v[0]["ok"], [0, 1]).all()
        for z in v[0].values():
            assert np.shape(z) == (9, 64) and z[3] == z[8] and np.isfinite(z).all()
        data[key] = np.array(trace), v[0]
rows = [
    [
        "host",
        "task",
        "seed",
        "max_rate_diff",
        "max_kl_diff",
        "same_output",
        "changed_labels",
        "native_delta_pp",
        "reversed_prior_delta_pp",
        "cross_host_drift_changes",
        "cross_host_ramp_changes",
    ]
]
for host in range(2):
    for task in tasks:
        for s in (1611, 1612):

            def get(h, m, task=task, s=s):
                return data[h, task, m, s]

            def success(h, m):
                return np.array(get(h, m)[1]["ok"], float)

            t, v = get(host, "drift")
            ref, w = get(host, "ramp")
            assert np.allclose(
                ref[:, 0],
                np.minimum(0.0009, 0.0003 * 1.3 ** np.arange(len(t))),
                rtol=0,
                atol=1e-12,
            )
            assert np.array_equal(t[0], ref[0])
            delta = success(host, "drift") - success(host, "ramp")
            rows.append(
                [
                    host + 2,
                    task,
                    s,
                    *np.max(abs(t - ref), axis=0),
                    int(v == w),
                    np.count_nonzero(delta),
                    delta[8].mean() * 100,
                    delta[7].mean() * 100,
                    *[
                        np.count_nonzero(success(0, m) - success(1, m))
                        for m in ("drift", "ramp")
                    ],
                ]
            )
for task in tasks:
    a = np.array([r[3:] for r in rows if r[1] == task])
    print(
        task,
        "ramp matches",
        sum(a[:, 0] < 1e-12),
        "equal outputs",
        a[:, 2].sum(),
        "label flips",
        a[:, 3].sum(),
        "mean pp",
        a[:, 4:6].mean(0),
        "host flips",
        a[:2, -2:].sum(0),
    )
if len(sys.argv) > 1:
    dest.write_bytes(
        gzip.compress(
            json.dumps(blocks, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
with (D / "rate117.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
