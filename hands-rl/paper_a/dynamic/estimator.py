"""Additional causal corrections applied through the same clipped action interface."""

import csv
import sys
from pathlib import Path

import numpy as np


def pairs(sensor, pilot, paths):
    a, b = sensor

    def shrink(v, rate):
        return rate * v + (1 - rate) * v.mean(-1, keepdims=True)

    def stage(v):
        return {
            "R": np.zeros_like(v),
            "M": v,
            "D": shrink(v, 0.5),
            "A": shrink(v, 0),
            "V": shrink(v, 0.25),
        }

    first = stage(a)
    last = stage(b)
    m = a.mean(-1, keepdims=True)
    z = pilot[1, :, None]
    align = np.where(m * b.mean(-1, keepdims=True) >= 0, 1.0, -1.0)
    last["T"] = shrink((b + align * a) / 2, 0.4)
    last["U"] = shrink((b + a) / 2, 0.4)
    last["E"] = last["T"].clip(-0.24, 0.24)
    out = []
    for path in paths:
        if path in ("XX", "NN"):
            out.append(np.zeros_like(sensor))
            continue
        x = first[path[0]]
        last["S"] = x * np.where(z * m >= 0, 1.0, -1.0)
        last["B"] = x * np.tanh(z * m / 0.14**2)
        last["C"] = x
        out.append(np.stack([x, last[path[1]]]))
    return np.stack(out, axis=1)


def simulate(rank, count, panel):
    from branches import TASKS, checkpoint, run, torch

    torch.set_num_threads(1)
    jobs = [
        (t, m, s)
        for t in TASKS
        for s in (
            [*range(3001, 3004), *range(3201, 3211)]
            if panel == "dev"
            else range(3301, 3311)
            if panel == "confirm"
            else range(3101, 3111)
        )
        for m in (["ppo", "sac", "td3", "trpo", "a2c"] if panel == "test" else ["ppo"])
    ]
    for key in jobs[rank::count]:
        if checkpoint(*key).exists():
            run(*key, condition="fusion")


def pack(folder, mode):
    from data import PATHS, ROOT, load

    d = load(mode)
    records = []
    with (ROOT / (mode + "_manifest.csv")).open() as h:
        for r in csv.DictReader(h):
            with np.load(
                folder
                / ("fusion" if mode in ("dev", "test", "confirm") else "fusion_" + mode)
                / "{task}_{method}_{seed}.npz".format(**r)
            ) as f:
                assert f["meta"][-1] == r["sha"]
                paths = f["paths"].tolist()
                assert paths == ["RR", "DD", "MM", "AA"] + [
                    a + b for a in "VA" for b in "VTSBRCUE"
                ] + ["XX", "NN"]
                records.append({k: f[k] for k in ["y", "h", "z", "first", "x"]})
    merged = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    for k in ["x", "z", "first"]:
        assert np.array_equal(merged[k], d[k])
    for k in ["y", "h"]:
        for p in ["RR", "DD", "MM", "XX", "NN"]:
            assert np.array_equal(merged[k][:, paths.index(p)], d[k][:, PATHS.index(p)])
    np.savez_compressed(
        ROOT / (mode + "_fusion.npz"), paths=paths, y=merged["y"], h=merged["h"]
    )
    print(mode, len(records), "paired controls agree")


if __name__ == "__main__":
    if sys.argv[1] == "simulate":
        simulate(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        pack(Path(sys.argv[2]), sys.argv[3])
