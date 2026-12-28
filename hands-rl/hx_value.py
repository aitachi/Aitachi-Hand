"""Paired sensing interventions with a common four-call prefix."""

import sys
from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT, choose
from hx_sense import make

MATERIALS = tuple(
    (1.2, r / 1000000) for r in (2000, 2400, 2800, 3200, 2100, 2500, 2900, 3100)
)


def trial(key):
    seed, d, shape, i, j = key
    cg_core.FRICTION = MATERIALS
    pi = actor(OUT / f"joint_{seed}.npz")
    bank = make(d, shape)
    case = (d, j, 107000000 + d * 100 + i)
    noise = np.random.default_rng(case[-1]).normal(0, 0.25)

    def simulate(delay, err=0):
        prefix = []

        def control(obs):
            t = len(prefix)
            prefix.append(obs[:10].astype(float).tolist())
            x = obs.copy()
            v = 2 if t >= 10 else (3 if t < 4 + delay else MATERIALS[j][1] * 1000 + err)
            x[11:13] = [1.0, v - 2]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] + (-0.8 * x[2] + 0.43 * x[12])
            return u

        z = bank.run(case, choose(d, 0), control)
        return prefix[:4], int(z["ok"]), len(prefix)

    runs = [simulate(6), simulate(0), simulate(2), simulate(2, noise)]
    assert all(r[0] == runs[0][0] for r in runs)
    if runs[0][2] <= 4:
        assert all(r == runs[0] for r in runs)
    return [key, runs[0][0], [r[1] for r in runs], [r[2] for r in runs]]


if __name__ == "__main__":
    part = int(sys.argv[1])
    seeds, diam, profiles, positions, materials = (
        ((11, 22, 33), (26, 28, 30), ("round", "mild"), range(4), range(4)),
        (
            (77, 88, 99, 110),
            (27, 29),
            ("round", "mild", "fillet90"),
            range(10, 14),
            range(4, 8),
        ),
    )[part]
    tasks = [
        (s, d, k, i, j)
        for s in seeds
        for d in diam
        for k in profiles
        for i in positions
        for j in materials
    ]
    with Pool(16) as pool:
        rows = pool.map(trial, tasks, chunksize=1)
    write(OUT / f"value_{part}.json", rows)
