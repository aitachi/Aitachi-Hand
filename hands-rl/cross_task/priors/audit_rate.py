"""Do not combine this held-out pair study with the main benchmark."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
out = D / "rate112.json.gz"
if len(sys.argv) > 1:
    records = [
        [json.loads(p.read_text()), json.loads(p.with_suffix(".trace").read_text())]
        for p in sorted(Path(sys.argv[1]).glob("*/*.json"))
    ]
else:
    records = json.loads(gzip.decompress(out.read_bytes()))
budgets = {
    "nav": 409600,
    "hopper": 606208,
    "grasp": 507904,
    "graspseq": 802816,
    "walker": 606208,
}
seeds = (1411, 1412, 1413)
arms = [
    "none",
    "prior",
    "noise",
    "exact",
    "delay",
    "noisy_delay",
    "shift",
    "shift_prior",
    "native",
]
data = {}
traces = {}
for (task, method, seed, steps, values), trace in records:
    k = task, method, seed
    assert (
        k not in data
        and len(values) == 1
        and len(trace) * 16384 == steps == budgets[task]
    )
    assert np.isfinite(trace).all()
    for x in values[0].values():
        assert np.shape(x) == (9, 64) and x[3] == x[8] and np.isfinite(x).all()
    assert np.isin(values[0]["ok"], [0, 1]).all()
    data[k] = np.mean(values[0]["ok"], axis=1) * 100
    traces[k] = trace
assert len(data) == 30
rows = [["task", "seed", "method", *arms]]
for task in budgets:
    for seed in seeds:
        assert traces[task, "ppo", seed][0] == traces[task, "drift", seed][0]
        for m in ("ppo", "drift"):
            rows.append([task, seed, m, *data[task, m, seed]])
x = np.array(
    [[[data[t, m, s] for s in seeds] for t in budgets] for m in ("ppo", "drift")]
)
for j in (8, 0, 1, 7):
    print(
        arms[j],
        x[:, :, :, j].mean((1, 2)),
        "by seed",
        np.diff(x[:, :, :, j], axis=0)[0].mean(0),
        "by task",
        np.diff(x[:, :, :, j], axis=0)[0].mean(1),
    )
if len(sys.argv) > 1:
    out.write_bytes(
        gzip.compress(
            json.dumps(records, allow_nan=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
with (D / "rate112.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)


# Paired difference-in-differences under sign reversal.
effects = x[1] - x[0]
for label, d in [
    ("native", effects[..., 8]),
    ("reversed with prior", effects[..., 7]),
    ("prior interaction", effects[..., 7] - effects[..., 6]),
]:
    vals = d.mean(0)
    boot = np.indices((3, 3, 3)).reshape(3, -1)
    print(
        label,
        "seed values",
        vals,
        "95% descriptive",
        np.percentile(vals[boot].mean(0), [2.5, 97.5], method="inverted_cdf"),
        "Walker",
        d[-1],
        "excluding Walker",
        d[:-1].mean(),
    )
