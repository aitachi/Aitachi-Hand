"""Fixed prior versus sensing on a coupled physical panel."""

import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import SEEDS, Bank, actor
from cg_refine import OUT, choose
from nx_control import shaped

MATERIALS = (
    (1.2, 0.002),
    (1.2, 0.00275),
    (1.2, 0.003),
    (1.2, 0.00325),
    (1.0, 0.002),
    (1.1, 0.002),
)
ARMS = [
    "nominal",
    "prior",
    "exact",
    "noise",
    "delay",
    "both",
    "net_only",
    "prior_no_net",
    "exact_no_net",
    "neutral",
    "prior_net",
    "prior_feedback",
]


@lru_cache(None)
def make(d, shape):
    bank = Bank()
    if shape != "round":
        bank.pool[d] = shaped(d, shape)
    return bank


def job(key):
    seed, d, shape, i, j = key
    cg_core.FRICTION = MATERIALS
    pi = actor(OUT / f"joint_{seed}.npz")
    case = (d, j, 102000000 + d * 100 + i)
    bank = make(d, shape)
    mu, rho = MATERIALS[j]
    rng = np.random.default_rng(case[-1])
    noisy = (mu + 0.05 * rng.normal(), rho + 0.00025 * rng.normal())
    rows = []
    for arm in ARMS:
        calls = []

        def policy(obs, arm=arm, calls=calls):
            t = len(calls)
            calls.append(t)
            x = obs.copy()
            hint = noisy if arm in ("noise", "both") else MATERIALS[j]
            if arm in ("prior", "prior_no_net"):
                hint = MATERIALS[2]
            if arm == "nominal" or t >= 10 or (arm in ("delay", "both") and t < 4):
                hint = MATERIALS[0]
            x[11:13] = [(hint[0] - 1.1) * 10, (hint[1] - 0.002) * 1000]
            fb = 1.0 if arm == "prior_feedback" and t < 10 else x[12]
            if arm == "prior_net" and t < 10:
                x[11:13] = [1.0, 1.0]
            u = (
                np.zeros(3)
                if arm in ("prior_no_net", "exact_no_net", "neutral")
                else pi(x).astype(float)
            )
            u[2] *= 0.3
            if arm not in ("net_only", "neutral"):
                u[2] += -0.8 * x[2] + 0.43 * fb
            return u

        r = bank.run(case, choose(d, 0), policy)
        rows.append([int(r["ok"]), len(calls), r["spin"], r["speed"], r["guard"]])
    if j == 2:
        assert rows[1] == rows[2] and rows[7] == rows[8]
    if j == 0:
        assert rows[0] == rows[2] == rows[4]
    return key, rows


if __name__ == "__main__":
    part = int(sys.argv[1])
    tasks = [
        (s, d, k, i, j)
        for i in range(2)
        for s in SEEDS[:3]
        for k in ("round", "oval", "fillet90", "hex")
        for d in (27, 28, 29)
        for j in range(6)
    ]
    if part == 1:
        tasks = [
            (s, 28, "round", i, j)
            for s in SEEDS
            for j in [1, 2, 3]
            for i in range(2, 8)
        ]
    if part == 2:
        tasks = [
            (s, d, k, i, j)
            for i in range(8, 11)
            for s in SEEDS[3:6]
            for k in ("round", "mild", "fillet90")
            for d in (26, 30)
            for j in range(6)
        ]
    with Pool(17 if part != 1 else 7) as p:
        data = list(p.imap_unordered(job, tasks))
    write(OUT / f"sense_{part}.json", sorted(data))
