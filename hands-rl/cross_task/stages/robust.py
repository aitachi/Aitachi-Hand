"""Scene and policy uncertainty, transfer rules and controls."""

import csv
import functools
import gzip
import json
import operator
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
rows = list(csv.DictReader((D / "rates.csv").open()))


def metrics(t, m, seeds):
    cases = [
        r
        for r in rows
        if r["panel"] == "full"
        and r["method"] == m
        and r["task"] == t
        and int(r["seed"]) in seeds
    ]
    assert len(cases) == len(seeds)
    return np.array(
        [
            [float(r[k]) for k in ["early", "late", "none", "native", "both"]]
            for r in cases
        ]
    )


tasks = ["nav", "hopper", "grasp", "graspseq", "walker"]
for m in ["ppo", "drift", "trpo"]:
    choices = []
    for t in tasks:
        a = np.vstack([metrics(x, m, [101, 202, 303]) for x in tasks if x != t])
        pick = int(a[:, 1].mean() > a[:, 0].mean())
        b = metrics(t, m, [404, 505])
        choices.append([pick, b[:, pick].mean(), *b.mean(0)])
    a = np.array(choices)
    print(m, a[:, 0], a.mean(0).round(3))
    print(
        "all seeds",
        np.vstack([metrics(t, m, [101, 202, 303, 404, 505]) for t in tasks]).mean(0),
    )


def bootstrap(raw):
    # Resample training seeds and placement IDs independently. Block common locations.
    base = {}
    for seed, d, rs in raw:
        for (diam, j, i), fake, z in rs:
            assert d == diam
            k = seed, d, j, i
            assert k not in base
            base[k] = np.array(z)[:, 0]
    keys = sorted({k[1:] for k in base})
    x = np.array([[base[s, *k] for k in keys] for s in range(11, 111, 11)])
    assert x.shape == (10, len(keys), 6)
    rng = np.random.default_rng(497)
    blocks = sorted({k[-1] for k in keys})
    ids = np.array([[i for i, k in enumerate(keys) if k[-1] == b] for b in blocks])
    y = x[:, ids, :].mean(2)
    sw = rng.multinomial(10, [0.1] * 10, size=20000) / 10
    n = len(blocks)
    cw = rng.multinomial(n, [1 / n] * n, size=20000) / n
    a = np.einsum("bs,sij,bi->bj", sw, y, cw, optimize=True) * 100
    for l, r in [(1, 2), (1, 4), (2, 5), (3, 0)]:
        print(
            l,
            r,
            round((x[:, :, l] - x[:, :, r]).mean() * 100, 3),
            np.percentile(a[:, l] - a[:, r], [2.5, 97.5]).round(3),
        )
    for d in sorted({k[0] for k in keys}):
        print(d, x[:, [k[0] == d for k in keys]].sum((0, 1)))
    for j in sorted({k[1] for k in keys}):
        print("rho index", j, x[:, [k[1] == j for k in keys]].sum((0, 1)))
    return x


raw = json.loads((G / "window.json").read_text())
x = bootstrap(raw)
print("reached second", sum(r[2][0][1] > 10 for s, d, rs in raw for r in rs))
assert x.shape[1] == 105
raw = functools.reduce(
    operator.iadd, [json.loads((G / f"local_{i}.json").read_text()) for i in (0, 1)], []
)
x = bootstrap(raw)
assert x.shape[1] == 72
print("local", x.sum((0, 1)))
print("28 mm by rho", x[:, 24:48].reshape(10, 3, 8, 6).sum((0, 2)))
r = json.loads((D / "../../handoff/transfer.json").read_text())
assert len({tuple(a[0]) for a in r}) == len(r) == 72
for i in range(1, 4):
    print(
        "engine",
        i,
        np.sum([[a[i]["ok"], a[i]["peak"] >= 6, a[i]["min_pairs"] >= 2] for a in r], 0),
    )
f = D / "clip.json.gz"
if len(sys.argv) > 1:
    raw = [
        json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*/*.json"))
    ]
    assert len(raw) == 20
    f.write_bytes(
        gzip.compress(
            json.dumps(raw, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
clip = {}
for t, m, s, n, v in json.loads(gzip.decompress(f.read_bytes())):
    assert n == 606208 and len(v) == 1
    for a in v[0].values():
        assert a[3] == a[7] == a[8]
    clip[t, m, s] = np.mean(v[0]["ok"], axis=1) * 100
for t in ["hopper", "walker"]:
    for m in ["ppo", "drift"]:
        print(
            "clip",
            t,
            m,
            np.mean([clip[t, m, s] for s in range(606, 1011, 101)], axis=0),
        )
