"""Validate atomic result files from the three workers. Do not impute missing cells."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
budgets = {
    "nav": 400000,
    "grasp": 500000,
    "graspseq": 800000,
    "walker": 600000,
    "hopper": 600000,
}
names = [
    "ppo",
    "ppo_kl",
    "ppo_rb",
    "tr_ppo_rb",
    "espo",
    "ppg",
    "trpo",
    "a2c",
    "grpo",
    "dapo",
    "sac",
    "td3",
    "sac_tr",
    "ppo_ent",
    "ppo_novc",
    "es",
    "acer",
    "ppo_e01",
    "ppo_e03",
    "branches",
]
branches = [
    "align_frozen",
    "align_ppo",
    "align_token",
    "align_token_free",
    "align_recap",
    "align_unconditional",
]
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
expected = {(t, m, s) for t in budgets for m in names for s in [1201, 1202, 1203]}
archive = D / "control.json.gz"
data = {}
if len(sys.argv) > 1:
    for path in sys.argv[1:]:
        for p in Path(path).glob("*/*.json"):
            r = json.loads(p.read_text())
            key = tuple(r[:3])
            assert key not in data or data[key] == r
            data[key] = r
else:
    for r in json.loads(gzip.decompress(archive.read_bytes())):
        assert tuple(r[:3]) not in data
        data[tuple(r[:3])] = r
rows = []
for k in sorted(data):
    t, m, s, n, v = data[k]
    assert k in expected and n >= budgets[t]
    labels = branches if m == "branches" else [m]
    assert len(v) == len(labels)
    for name, a in zip(labels, v):
        for x in a.values():
            assert np.shape(x) == (9, 64) and np.isfinite(x).all() and x[3] == x[8]
        assert np.isin(a["ok"], [0, 1]).all()
        steps = (n // 16384 // 2) * 16384 if name == "align_frozen" else n
        rows.append([t, name, s, steps, *np.mean(a["ok"], axis=1) * 100])
assert data
if len(sys.argv) > 1:
    if archive.exists():
        for r in json.loads(gzip.decompress(archive.read_bytes())):
            assert data[tuple(r[:3])] == r, "Lost or changed source"
    archive.write_bytes(
        gzip.compress(
            json.dumps(
                [data[k] for k in sorted(data)], separators=(",", ":"), allow_nan=False
            ).encode(),
            mtime=0,
        )
    )
for f, items in [
    ("control.csv", [["task", "method", "seed", "steps", *arms], *rows]),
    ("missing.csv", [["task", "method", "seed"], *sorted(expected - set(data))]),
]:
    with (D / f).open("w", newline="") as out:
        csv.writer(out, lineterminator="\n").writerows(items)
print(len(data), "of", len(expected), "jobs;", len(rows), "policy evaluations")
for t in budgets:
    z = [r[4:] for r in rows if r[0] == t and r[1] == "ppo"]
    if z:
        print(t, "PPO", len(z), np.mean(z, 0).round(2))
