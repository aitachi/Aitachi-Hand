"""Frozen prefix estimate, sensor routing and mismatch detection on unseen starts."""

import json
from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT, choose
from hx_sense import make

PARAMS = tuple((mu, r / 1000) for mu in (1.1, 1.2) for r in (2.1, 2.4, 2.8, 3.1))
mean, std, beta = map(np.asarray, json.loads((OUT / "identify.json").read_text())[1])


def trial(key):
    seed, d, k, i, j = key
    cg_core.FRICTION = PARAMS
    if make.cache_info().currsize >= 3:
        make.cache_clear()
    bank = make(d, k)
    pi = actor(OUT / f"joint_{seed}.npz")
    case = d, j, 139000000 + 100 * d + i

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
            if mode != "hold" and (7 if mode == "late" else 4) <= t < 10:
                v = f = PARAMS[j][1] * 1000 + {"plus": 0.2, "minus": -0.2}.get(
                    mode, 0.0
                )
            x[11:13] = [1.0, v - 2]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * np.float32(f - 2)
            return u

        z = bank.run(case, choose(d, 0), controller)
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

    arms = [run(m) for m in ("hold", "read", "late", "plus", "minus")]
    assert all(a[:2] == arms[0][:2] for a in arms)
    return [key, *arms[0][:2], [a[2:] for a in arms]]


if __name__ == "__main__":
    keys = [
        (s, d, k, i, j)
        for s in (88, 99)
        for d in (27, 28, 29)
        for k in ("round", "fillet90")
        for i in range(6)
        for j in range(8)
    ]
    with Pool(10, maxtasksperchild=12) as pool:
        write(OUT / "gate139.json", pool.map(trial, keys, chunksize=1))
