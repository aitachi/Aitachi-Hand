"""Follow-up blocks. Select a mount BEFORE the trial from training probes only."""

import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

from cg import write
from cg_core import (
    OUT,
    SEEDS,
    TEST,
    TRAIN,
    Bank,
    actor,
    cases,
    feasible,
    quality,
    read,
    space,
)

bank = Bank()


@lru_cache(None)
def choose(d, j):
    k = [0, 2, 1, 1, 3][j]
    designs = []
    for t in space():
        if not t["eligible"]:
            continue
        p = t["p"]
        v = 0.0
        for ref in TRAIN:
            data = read(OUT / f"scan_{ref}_{p}.json")["rows"]
            a = data[k]
            s = quality(a) + 0.6 * feasible(a) + 0.2 * min(1, max(0, a["spin"] / 360))
            if j == 2:
                s = 0.6 * s + 0.4 * quality(data[0])
            v += np.exp(-0.6 * (d - ref) ** 2) * s
        designs.append((v + 0.04 * t["score"], p))
    return max(designs)[1]


def evaluate(job):
    method, seed, split = job
    pi = actor(OUT / f"joint_{seed}.npz")
    p = read(OUT / f"joint_{seed}.json")["pose"]
    rows = []
    stored = False
    for c in cases(split):
        d, j, _s = c
        pose = p if method == "replay" else choose(d, j)
        mode = "full"
        policy = pi
        if method == "ik":
            mode = "zero"
            policy = None
        if method == "servo":
            policy = None
        if method in ("track", "shield"):

            def policy(obs):
                u = pi(obs).astype(float)
                # Proportional correction to the running yaw error and rolling drag.
                u[2] = 0.30 * u[2] - 0.8 * obs[2] + 0.43 * obs[12]
                if method == "shield":
                    u[0] = np.clip(u[0], -0.4, 0.4)
                    u[1] = np.clip(u[1], -0.4, 0.4)
                    u[2] = np.clip(u[2], -0.85, 0.85)
                return u

        save = (
            split == "confirm"
            and seed == 11
            and method == "track"
            and d == 27
            and j == 0
            and not stored
        )
        row = bank.run(c, pose, policy, mode, OUT / "example.npz" if save else None)
        if save:
            stored = True
        rows.append(row)
    write(OUT / f"extra_{split}_{method}_{seed}.json", rows)
    print(job, sum(r["ok"] for r in rows), flush=True)


if __name__ == "__main__":
    split = sys.argv[1]
    jobs = []
    for d in TRAIN + TEST:
        bank.reset((d, 0, 1), 14)
    for token in sys.argv[3:]:
        method, n = token.split("/")
        jobs.extend((method, seed, split) for seed in SEEDS[: int(n)])
    with Pool(int(sys.argv[2])) as pool:
        pool.map(evaluate, jobs, chunksize=1)
