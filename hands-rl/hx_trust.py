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
    case = (d, j, 109000000 + d * 100 + i)
    noise = np.random.default_rng(case[-1]).normal(0, 0.25)

    def simulate(mode, err=0):
        prefix = []

        def control(obs):
            t = len(prefix)
            prefix.append(obs[:10].astype(float).tolist())
            x = obs.copy()
            v = 3.0
            if t >= 10:
                v = 2.0
            elif t >= 4 and mode != "hold":
                diff = MATERIALS[j][1] * 1000 + err - 3.0
                if mode == "half":
                    diff *= 0.5
                if mode == "clip":
                    diff = np.clip(diff, -0.25, 0.25)
                if mode == "reject" and abs(diff) > 0.25:
                    diff = 0.0
                v += diff
            x[11:13] = [1.0, v - 2]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] + (-0.8 * x[2] + 0.43 * x[12])
            return u

        z = bank.run(case, choose(d, 0), control)
        return prefix[:4], int(z["ok"]), len(prefix)

    runs = [simulate("hold")] + [
        simulate(m, e) for e in (0, noise) for m in ("exact", "half", "clip", "reject")
    ]
    assert all(r[0] == runs[0][0] for r in runs)
    if runs[0][2] <= 4:
        assert all(r == runs[0] for r in runs)
    return [key, runs[0][0], [r[1] for r in runs], [r[2] for r in runs]]


if __name__ == "__main__":
    part = int(sys.argv[1])
    seeds, diam, profiles, positions, materials = (
        (44, 55, 66, 77),
        (27, 28, 29),
        ("round", "mild", "fillet90"),
        range(3),
        range(4, 8),
    )
    tasks = [
        (s, d, k, i, j)
        for s in seeds
        for d in diam
        for k in profiles
        for i in positions
        for j in materials
    ]
    with Pool(16) as pool:
        rows = pool.map(trial, tasks[part::2], chunksize=1)
    write(OUT / f"trust_{part}.json", rows)
