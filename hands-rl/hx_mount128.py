"""Paired pre-contact mount interventions with a fixed post-lift prior."""

from functools import partial
from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT, choose
from hx_early127 import PARAMS, make


def trial(key, panel=128):
    d, k, i, j = key
    cg_core.FRICTION = (
        tuple((1.2, r / 1000) for r in (2.2, 2.4, 2.6, 2.8))
        if panel in (131, 132)
        else PARAMS
    )
    if panel == 136:
        cg_core.FRICTION = tuple(
            (mu, r / 1000) for mu in (1.1, 1.2) for r in (2.1, 2.3, 2.7, 2.9)
        )
    if make.cache_info().currsize >= 3:
        make.cache_clear()
    bank = make(d, k)
    case = d, j, panel * 1000000 + 100 * d + i
    seeds = (11, 22, 44, 66) if panel in (128, 133, 134, 135) else (33, 55, 77, 99)
    if panel in (131, 132):
        seeds = (55, 77, 88, 110) if panel == 131 else (33, 77, 99)
    rows = []
    for p in (choose(d, 0), 0, 1):
        arms = []
        prev = None
        for s in seeds:
            pi = actor(OUT / f"joint_{s}.npz")
            calls = []

            def controller(obs, pi=pi, calls=calls):
                x = obs.copy()
                x[11:13] = [1.0, float(len(calls) < 10)]
                calls.append(1)
                u = pi(x).astype(float)
                u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * float(x[12])
                return u

            z = bank.run(case, p, controller)
            x = bank.e.x[:300]
            start = z["launch"]
            pre = [
                start,
                int(x[start:, 36].sum()),
                int(x[:, 37].sum()),
                float(x[:, 29:32].max()),
                float(np.sort(x[start:, 29:32], axis=1)[:, 1].min()),
            ]
            if arms:
                assert pre == prev
            prev = pre
            arms.append(
                [
                    int(z["ok"]),
                    len(calls),
                    z["spin"],
                    z["peak"],
                    z["min_pairs"],
                    z["steps"],
                ]
            )
        rows.append([p, pre, arms])
    return key, rows


def simulate(panel):
    label = {
        128: "mount128",
        129: "confirm129",
        130: "low130",
        131: "transfer131",
        132: "repeat132",
        136: "paired136",
        **{k: f"cal{k}" for k in (133, 134, 135)},
    }[panel]
    shapes = (
        ("round", "fillet90", "oval", "fillet65")
        if panel == 128
        else ("round", "fillet90")
    )
    if panel in (131, 132, 136):
        shapes = ("round", "fillet90", "mild", "fillet85")
    materials = {
        128: range(6),
        129: range(3, 6),
        130: range(3),
        131: range(4),
        132: range(4),
        136: range(8),
        **{k: range(3, 6) for k in (133, 134, 135)},
    }[panel]
    keys = [
        (d, k, i, j)
        for d in (26, 28, 30)
        for k in shapes
        for i in range(5 if panel == 136 else 6 if panel in (131, 132) else 8)
        for j in materials
    ]
    with Pool(12, maxtasksperchild=24) as pool:
        write(
            OUT / (label + ".json"),
            pool.map(partial(trial, panel=panel), keys, chunksize=1),
        )


if __name__ == "__main__":
    import sys

    simulate(int(sys.argv[1]) if len(sys.argv) > 1 else 128)
