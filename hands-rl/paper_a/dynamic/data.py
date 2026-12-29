"""Lossless paired records. No training simulator dependencies for the analysis."""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = ["nav", "hopper", "grasp", "graspseq", "walker"]
METH = ["ppo", "sac", "td3", "trpo", "a2c"]
A = "PRMD"
B = ["PRMD", "PRMD", "PRMDCF", "PRMDCF"]
PATHS = [a + b for a, bs in zip(A, B, strict=True) for b in bs] + ["XX", "NN"]
F = [np.array([PATHS.index(a + b) for b in bs]) for a, bs in zip(A, B, strict=True)]
N = 128
H = 0.002
PRICE = 0.01


def write(name, rows):
    with (ROOT / (name + ".csv")).open("w", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pack(folder, mode):
    seeds = {
        "dev": [*range(3001, 3004), *range(3201, 3211)],
        "test": range(3101, 3111),
        "confirm": range(3301, 3311),
        **{k: range(3101, 3111) for k in ("noisy", "offset", "drop", "stale")},
    }[mode]
    methods = METH if mode == "test" else ["ppo"]
    meta = []
    records = []
    for t in TASKS:
        for s in seeds:
            for m in methods:
                name = f"{t}_{m}_{s}.npz"
                with np.load(folder / name, allow_pickle=False) as f:
                    assert f["paths"].tolist() == PATHS
                    steps, v, dev, updates, sha = f["meta"]
                    meta.append(
                        {
                            "task": t,
                            "method": m,
                            "seed": s,
                            "steps": int(steps),
                            "torch": v,
                            "device": dev,
                            "critic_updates": int(updates),
                            "sha": sha,
                        }
                    )
                    records.append(
                        {k: f[k] for k in ["z", "x", "first", "mid", "y", "h"]}
                    )
    assert len({r["sha"] for r in meta}) == len(meta)
    for r in meta:
        b = [400000, 600000, 500000, 800000, 600000][TASKS.index(r["task"])]
        unit = 64 if r["method"] in ("sac", "td3") else 16384
        assert r["steps"] == (b + unit - 1) // unit * unit
        assert r["critic_updates"] == (
            (r["steps"] // 64 - 62) * 16 if unit == 64 else 0
        )
    write(mode + "_manifest", meta)
    np.savez_compressed(
        ROOT / (mode + ".npz"),
        **{k: np.stack([r[k] for r in records]) for k in records[0]},
    )
    print(mode, len(meta), sum(r["steps"] for r in meta))


def load(mode):
    rows = list(csv.DictReader((ROOT / (mode + "_manifest.csv")).open()))
    with np.load(ROOT / (mode + ".npz"), allow_pickle=False) as f:
        d = {k: f[k].reshape((-1, *f[k].shape[2:])).astype(float) for k in f.files}
    for k in ["task", "seed", "method"]:
        d[k] = np.repeat([int(r[k]) if k == "seed" else r[k] for r in rows], N)
    d["group"] = np.tile(np.repeat(np.arange(8), 16), len(rows))
    y, h = d["y"], d["h"]
    assert y.shape == h.shape == (N * len(rows), 22)
    assert np.isin(y, [0, 1]).all() and (h >= 1).all()
    for w in (y, h):
        assert np.array_equal(w[:, -1], w[:, -2])
        for idx in F:
            dead = h[:, idx[0]] <= 8
            assert np.all(w[dead][:, idx] == w[dead][:, idx[:1]])
    for k in ["z", "first", "x", "mid"]:
        assert np.isfinite(d[k]).all()
    return d


def subset(d, mask):
    return {k: v[mask] for k, v in d.items()}


def collect(d, keys):
    return subset(d, np.isin(d["task"], keys))


if __name__ == "__main__":
    pack(Path(sys.argv[1]), sys.argv[2])
    load(sys.argv[2])
