"""Circular mesh resolution control matched to the mildly elliptical profile."""

import json
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT
from nx_control import make_profile


@lru_cache(None)
def make(d, k):
    bank = cg_core.Bank()
    theta = np.arange(k) * 2 * np.pi / k
    bank.pool[d] = make_profile(d, np.c_[np.cos(theta), np.sin(theta)])
    return bank


PARAMS = tuple(
    (mu, r / 1000) for mu in (1.16, 1.18, 1.2, 1.22) for r in (2.4, 2.95, 3.05, 3.15)
)
mean, std, beta = map(np.asarray, json.loads((OUT / "identify.json").read_text())[1])


def trial(key):
    seed, d, k, i, j = key
    cg_core.FRICTION = PARAMS
    if make.cache_info().currsize >= 3:
        make.cache_clear()
    bank = make(d, k)
    pi = actor(OUT / f"joint_{seed}.npz")
    case = d, j, 145000000 + 100 * d + i

    def run(mode, pose):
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
            if mode != "hold" and (7 if mode == "late" else 4) <= t < 10:
                v = f = PARAMS[j][1] * 1000
            x[11:13] = [1.0, v - 2]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * np.float32(f - 2)
            return u

        z = bank.run(case, pose, controller)
        return [
            prefix[:4],
            est,
            int(z["ok"]),
            len(prefix),
            z["guard"],
            z["spin"],
            z["peak"],
            z["min_pairs"],
            z["steps"],
        ]

    arms = []
    for pose in (14, 0):
        arms.append([pose, run("hold", pose)[2:]])
    return [key, arms]


if __name__ == "__main__":
    keys = [
        (s, d, k, i, j)
        for s in (22, 77)
        for d in (26,)
        for k in (32, 128)
        for i in range(6)
        for j in range(16)
    ]
    with Pool(10, maxtasksperchild=12) as pool:
        write(OUT / "sides142.json", pool.map(trial, keys, chunksize=1))
