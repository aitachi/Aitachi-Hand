"""Factor the network hint and deterministic channel at fixed action bounds."""

import sys
from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT, choose
from hx_sense import make

RHO = (2.1, 2.5, 2.9, 3.1)


def trial(key):
    s, d, k, i, j, base = key
    cg_core.FRICTION = tuple((1.2, v * 0.001) for v in RHO)
    # Each cached mesh retains simulator state. Bound memory per worker.
    if make.cache_info().currsize >= 3:
        make.cache_clear()
    bank = make(d, k)
    pi = actor(OUT / f"joint_{s}.npz")
    case = d, j, base + 100 * d + i

    # One reading independent of the policy and actual material.
    eps = np.random.default_rng(120000000 + d * 100 + i).normal(0, 0.25)
    true = RHO[j]

    def simulate(net, feedback):
        calls = []

        def control(obs):
            t = len(calls)
            calls.append(t)
            v = 2 if t >= 10 else net
            fb = 2 if t >= 10 else feedback
            x = obs.copy()
            x[11:13] = [1.0, v - 2.0]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] + (-0.8 * x[2] + 0.43 * float(np.float32(fb - 2)))
            return u

        res = bank.run(case, choose(d, 0), control)
        return [int(res["ok"]), len(calls), res["guard"]]

    results = [
        simulate(a, b)
        for a, b in [
            (3, 3),
            (true, true),
            (true, 3),
            (3, true),
            (2, 2),
            (true + eps, true + eps),
            (true + 0.5, true + 0.5),
            (true - 0.5, true - 0.5),
        ]
    ]
    return [key, results]


if __name__ == "__main__":
    rank = int(sys.argv[1])
    tasks = [
        (s, d, k, i, j, base)
        for seeds, base, count in [
            ((44, 99), 120500000, 10),
        ]
        for s in seeds
        for d in (27, 28, 29)
        for k in ("round", "mild", "fillet90")
        for i in range(count)
        for j in range(4)
    ]
    with Pool(10, maxtasksperchild=12) as pool:
        rows = pool.map(trial, [k for k in tasks if k[3] % 2 == rank], chunksize=1)
    write(OUT / f"path120_{rank}.json", rows)
