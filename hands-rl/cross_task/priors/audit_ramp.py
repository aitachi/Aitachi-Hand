"""Test whether the KL feedback has an effect beyond its learning-rate schedule."""

import gzip
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
archive = D / "ramp.json.gz"
if len(sys.argv) > 1:
    r = [
        [json.loads(p.read_text()), json.loads(p.with_suffix(".trace").read_text())]
        for p in sorted(Path(sys.argv[1]).glob("*/*.json"))
    ]
else:
    r = json.loads(gzip.decompress(archive.read_bytes()))
methods = ["ppo", "drift", "ramp", "mean"]
a = {}
t = {}
for (task, m, s, n, v), trace in r:
    assert task == "walker" and n == 606208 and len(v) == 1 and (m, s) not in a
    assert np.shape(trace) == (37, 2) and np.isfinite(trace).all()
    for z in v[0].values():
        assert np.shape(z) == (9, 64) and z[3] == z[8] and np.isfinite(z).all()
    assert np.isin(v[0]["ok"], [0, 1]).all()
    t[m, s] = np.array(trace)
    a[m, s] = v
assert len(a) == 32
ramp = np.array([min(0.0009, 0.0003 * 1.3**i) for i in range(37)])
seeds = range(1511, 1519)
for s in seeds:
    assert np.allclose(t["ramp", s][:, 0], ramp, atol=1e-12, rtol=0)
    assert np.allclose(t["mean", s][:, 0], ramp.mean(), atol=1e-12, rtol=0)
    assert np.all(t["ppo", s][:, 0] == 0.0003)
    assert np.array_equal(t["drift", s][0], t["ppo", s][0])
print(
    "identical rates, traces, outcomes",
    sum(np.array_equal(t["drift", s][:, 0], ramp) for s in seeds),
    sum(np.array_equal(t["drift", s], t["ramp", s]) for s in seeds),
    sum(a["drift", s] == a["ramp", s] for s in seeds),
)
print(
    "max lr and KL differences",
    np.max([abs(t["drift", s] - t["ramp", s]) for s in seeds], axis=(0, 1)),
)
print("steps at cap", [sum(t["drift", s][:, 0] == 0.0009) for s in seeds])
prior = json.loads(gzip.decompress((D / "rate112.json.gz").read_bytes()))
for task in ("nav", "grasp", "graspseq", "hopper", "walker"):
    matches = []
    for (k, m, seed, n, v), trace in prior:
        if k == task and m == "drift":
            ref = np.minimum(0.0009, 0.0003 * 1.3 ** np.arange(len(trace)))
            matches.append(np.max(abs(np.array(trace)[:, 0] - ref)) < 1e-12)
    print(task, sum(matches), len(matches))
x = np.array([[a[m, s][0]["ok"] for s in seeds] for m in methods]).mean(-1) * 100
signs = np.array(list(product([-1, 1], repeat=8)))
for j in (8, 7, 6):
    print(j, x[:, :, j].mean(1))
    for i in (1, 2, 3):
        d = x[i, :, j] - x[0, :, j]
        print(
            methods[i],
            d,
            "paired mean",
            d.mean(),
            "p",
            np.mean(abs(signs @ d) >= abs(d.sum())),
        )
if len(sys.argv) > 1:
    archive.write_bytes(
        gzip.compress(
            json.dumps(r, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
