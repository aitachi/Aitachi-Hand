"""Equal-duration interventions at the first and fifth residual calls."""

from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT, choose
from hx_sense import make

PARAMS = tuple((mu, r / 1000) for mu in (1.0, 1.2) for r in (2, 2.5, 3))
ARMS = ("hold", "early", "network", "feedback", "late", "noise")


def trial(key):
    seed, d, k, i, j = key
    cg_core.FRICTION = PARAMS
    if make.cache_info().currsize >= 3:
        make.cache_clear()
    bank = make(d, k)
    pi = actor(OUT / f"joint_{seed}.npz")
    case = d, j, 127000000 + 100 * d + i
    rho = PARAMS[j][1] * 1000
    noisy = float(
        np.clip(rho + np.random.default_rng(case[2]).normal(0, 0.25), 2.0, 3.0)
    )

    def run(mode):
        prefix = []

        def controller(obs):
            t = len(prefix)
            x = obs.copy()
            prefix.append(x[:10].tolist())
            v = f = 3.0 if t < 10 else 2.0
            if t < 4:
                if mode in ("early", "network"):
                    v = rho
                if mode in ("early", "feedback"):
                    f = rho
                if mode == "noise":
                    v = f = noisy
            if 4 <= t < 8 and mode == "late":
                v = f = rho
            x[11:13] = [1.0, v - 2]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * np.float32(f - 2)
            return u

        z = bank.run(case, choose(d, 0), controller)
        return prefix[:4], [int(z["ok"]), len(prefix), z["guard"], z["spin"]]

    runs = [run(m) for m in ARMS]
    assert all(x[0][:1] == runs[0][0][:1] for x in runs)
    assert runs[0][0] == runs[4][0]
    if rho == 3:
        assert all(r == runs[0] for r in runs[:5])
    return key, noisy, [r[1] for r in runs]


if __name__ == "__main__":
    keys = [
        (s, d, k, i, j)
        for s in (33, 55, 77, 99)
        for d in (26, 28, 30)
        for k in ("round", "fillet90", "oval", "fillet65")
        for i in range(5)
        for j in range(6)
    ]
    with Pool(12, maxtasksperchild=20) as pool:
        write(OUT / "early127.json", pool.map(trial, keys, chunksize=1))
