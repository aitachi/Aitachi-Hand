"""Third follow-up. New placements, clean vs misspecified friction hints, matched tracking."""

import sys
from multiprocessing import Pool

import numpy as np

from cg import write
from cg_core import FRICTION
from cg_refine import OUT, SEEDS, TEST, TRAIN, actor, bank, choose


def stress_cases():
    return [
        (d, j, 830000 + d * 100 + j * 10 + i)
        for d in TRAIN + TEST
        for j in range(5)
        for i in range(3)
    ]


def job(token):
    variant, seed = token
    pi = actor(OUT / f"joint_{seed}.npz")
    rows = []
    for c in stress_cases():
        d, j, _s = c
        hint = 0 if variant in ("default", "control_default", "sensor") else j
        mount_hint = 0 if variant in ("default", "control_default", "mount") else j

        def policy(obs, hint=hint):
            x = obs.copy()
            mu, rho = FRICTION[hint]
            x[11:13] = [(mu - 1.1) * 10, (rho - 0.002) * 1000]
            u = np.zeros(3) if variant.startswith("control") else pi(x).astype(float)
            u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * x[12]
            return u

        row = bank.run(c, choose(d, mount_hint), policy)
        rows.append(row)
    write(OUT / f"stress_{variant}_{seed}.json", rows)
    print(token, sum(t["ok"] for t in rows), flush=True)


if __name__ == "__main__":
    for d in TRAIN + TEST:
        bank.reset((d, 0, 1), 14)
    jobs = [(v, s) for s in SEEDS for v in ("clean", "default")] + [
        ("control", 11),
        ("control_default", 11),
    ]
    if "cross" in sys.argv:
        jobs = [(v, s) for s in SEEDS for v in ("sensor", "mount")]
    with Pool(22) as pool:
        pool.map(job, jobs, chunksize=1)
