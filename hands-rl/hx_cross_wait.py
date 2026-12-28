"""Fixed acquisition schedule, identical delivery within each matched pair."""

import sys
from multiprocessing import Pool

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

    def simulate(prior, delay):
        calls = []

        def control(obs):
            t = len(calls)
            calls.append(t)
            v = 2 if t >= 10 else prior if t < delay else RHO[j]
            x = obs.copy()
            x[11:13] = [1.0, v - 2.0]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] + (-0.8 * x[2] + 0.43 * x[12])
            return u

        res = bank.run(case, choose(d, 0), control)
        return [int(res["ok"]), len(calls), res["guard"]]

    results = [simulate(prior, delay) for delay in (2, 4, 6, 8) for prior in (2.0, 3.0)]
    return [key, results]


if __name__ == "__main__":
    rank = int(sys.argv[1])
    tasks = [
        (s, d, "fillet90", i, j, base)
        for seeds, base, count in [
            ((22, 44, 77, 110), 112000000, 4),
            ((11, 33, 66, 99), 114000000, 3),
        ]
        for s in seeds
        for d in (27, 28, 29)
        for i in range(count)
        for j in range(4)
    ]
    with Pool(10, maxtasksperchild=12) as pool:
        rows = pool.map(trial, tasks[rank::2], chunksize=1)
    write(OUT / f"cross_wait_{rank}.json", rows)
