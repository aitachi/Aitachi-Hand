"""Frozen ORCA correction, same nominal mount and controller in all arms."""

from multiprocessing import Pool

import numpy as np

from cg import write
from cg_core import FRICTION
from cg_refine import OUT, SEEDS, TEST, TRAIN, actor, bank, choose


def job(key):
    seed, d = key
    pi = actor(OUT / f"joint_{seed}.npz")
    rows = []
    for j in range(5):
        for i in range(3):
            case = (d, j, 96000000 + d * 100 + j * 10 + i)
            fake = int(np.random.default_rng(case[-1]).integers(5))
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
            if j == 0:
                assert all(v == result[0] for v in result[:4])
            rows.append([case, fake, result])
    return [seed, d, rows]


if __name__ == "__main__":
    with Pool(18) as p:
        data = list(
            p.imap_unordered(job, [(s, d) for s in SEEDS for d in TRAIN + TEST])
        )
    write(OUT / "window.json", sorted(data))
