"""One reading. Switch its mount, neural input and feedback pathways independently."""

import json
from multiprocessing import Pool

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT, choose
from hx_sense import make

D = (26, 28, 30)
K = ("round", "fillet90")
TABLE = json.loads((OUT / "choices137.json").read_text())
MAT = tuple((mu, r / 1000) for mu in (1.1, 1.2) for r in (2.15, 2.45, 2.85, 3.0))


def trial(key):
    d, k, i, j = key
    cg_core.FRICTION = MAT
    if make.cache_info().currsize >= 3:
        make.cache_clear()
    bank = make(d, k)
    case = d, j, 137000000 + 100 * d + i
    h, l = D.index(d), K.index(k)
    poses = (choose(d, 0), 0, 1)
    v = MAT[j][1] * 1000 - 2.0
    prior = poses[TABLE["prior"][h][l]]
    measured = poses[TABLE["measured"][h][l][round(v * 2)]]

    def run(pi, p, net, fb):
        count = 0

        def control(obs):
            nonlocal count
            x = obs.copy()
            x[11:13] = [1.0, net if count < 10 else 0.0]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * (fb if count < 10 else 0.0)
            count += 1
            return u

        z = bank.run(case, p, control)
        return [int(z["ok"]), count, z["steps"], z["spin"], z["peak"], z["min_pairs"]]

    out = []
    for seed in (33, 55, 77, 99):
        pi = actor(OUT / f"joint_{seed}.npz")
        cache = {}
        arms = []
        for code in range(8):
            args = (
                measured if code & 4 else prior,
                v if code & 2 else 1.0,
                v if code & 1 else 1.0,
            )
            if args not in cache:
                cache[args] = run(pi, *args)
            arms.append(cache[args])
        out.append([len(cache), arms])
    return key, prior, measured, out


if __name__ == "__main__":
    keys = [(d, k, i, j) for d in D for k in K for i in range(5) for j in range(8)]
    with Pool(12, maxtasksperchild=24) as pool:
        write(OUT / "factor137.json", pool.map(trial, keys, chunksize=1))
