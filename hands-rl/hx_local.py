"""Frozen ORCA correction, same nominal mount and controller in all arms."""

import sys
from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_refine import OUT, SEEDS, actor, bank, choose

FRICTION = (
    (1.2, 0.002),
    (1.2, 0.00275),
    (1.2, 0.003),
    (1.2, 0.00325),
)


def job(key):
    cg_core.FRICTION = FRICTION
    seed, d = key
    pi = actor(OUT / f"joint_{seed}.npz")
    rows = []
    for j in range(1, 4):
        for i in range(8):
            case = (d, j, 98000000 + d * 100 + i)
            fake = int(np.random.default_rng(case[-1]).integers(1, 4))
            result = []
            for hints in [(0, 0), (j, 0), (0, j), (j, j), (fake, 0), (0, fake)]:
                calls = []

                def policy(obs, hints=hints, calls=calls):
                    x = obs.copy()
                    hint = hints[int(len(calls) >= 10)]
                    calls.append(hint)
                    mu, rho = FRICTION[hint]
                    x[11:13] = [(mu - 1.1) * 10, (rho - 0.002) * 1000]
                    u = pi(x).astype(float)
                    u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * x[12]
                    return u

                r = bank.run(case, choose(d, 0), policy)
                result.append(
                    [int(r["ok"]), len(calls), r["spin"], r["speed"], r["guard"]]
                )
            if j == fake:
                assert result[1:3] == result[4:6]
            rows.append([case, fake, result])
    return [seed, d, rows]


if __name__ == "__main__":
    part = int(sys.argv[1])
    with Pool(15) as p:
        data = list(
            p.imap_unordered(
                job, [(s, d) for s in SEEDS[part::2] for d in (27, 28, 29)]
            )
        )
    write(OUT / f"local_{part}.json", sorted(data))
