"""Paired potential outcomes for the fifth-call sensing decision."""

import json
from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT, choose
from hx_sense import make

PARAMS = tuple((mu, r / 1000) for mu in (1.1, 1.2) for r in (2.2, 2.5, 2.8))
mean, std, beta = map(np.asarray, json.loads((OUT / "identify.json").read_text())[1])


def trial(key):
    seed, d, k, i, j = key
    cg_core.FRICTION = PARAMS
    if make.cache_info().currsize >= 3:
        make.cache_clear()
    bank = make(d, k)
    pi = actor(OUT / f"joint_{seed}.npz")
    case = d, j, 125000000 + 100 * d + i

    def run(mode):
        prefix = []
        est = None

        def controller(obs):
            nonlocal est
            t = len(prefix)
            x = obs.copy()
            prefix.append(x[:10].astype(float).tolist())
            if t == 4:
                est = float(
                    np.clip(
                        np.r_[1.0, (np.ravel(prefix[:4]) - mean) / std] @ beta, 2.0, 3.2
                    )
                )
            v = f = 3.0 if t < 10 else 2.0
            if 4 <= t < 10 and mode == "read":
                v = f = PARAMS[j][1] * 1000
            x[11:13] = [1.0, v - 2]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * np.float32(f - 2)
            return u

        z = bank.run(case, choose(d, 0), controller)
        return [prefix[:4], est, int(z["ok"]), len(prefix), z["guard"]]

    arms = [run(m) for m in ("hold", "read")]
    assert all(a[:2] == arms[0][:2] for a in arms)
    return [key, *arms[0][:2], [a[2:] for a in arms]]


if __name__ == "__main__":
    keys = [
        (s, d, k, i, j)
        for s in (11, 22, 55, 99)
        for d in (26, 28, 30)
        for k in ("round", "mild", "fillet90")
        for i in range(8)
        for j in range(6)
    ]
    with Pool(14, maxtasksperchild=12) as pool:
        write(OUT / "value125.json", pool.map(trial, keys, chunksize=1))
