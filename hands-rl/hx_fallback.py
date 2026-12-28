"""Fixed prior versus sensing on a coupled physical panel."""

from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import SEEDS, actor
from cg_refine import OUT, choose
from hx_sense import make

MATERIALS = (
    (1.2, 0.002),
    (1.2, 0.00275),
    (1.2, 0.003),
    (1.2, 0.00325),
    (1.0, 0.002),
    (1.1, 0.002),
)
ARMS = [
    "prior",
    "exact",
    "nominal_wait",
    "prior_wait",
    "prior_wait_noise",
    "nominal_short",
    "prior_long",
]


def job(key, materials=MATERIALS, arms=ARMS):
    seed, d, shape, i, j = key
    cg_core.FRICTION = materials
    pi = actor(OUT / f"joint_{seed}.npz")
    case = (d, j, 102000000 + d * 100 + i)
    bank = make(d, shape)
    mu, rho = materials[j]
    rng = np.random.default_rng(case[-1])
    noisy = (mu + 0.05 * rng.normal(), rho + 0.00025 * rng.normal())
    rows = []
    for arm in arms:
        calls = []

        def policy(obs, arm=arm, calls=calls):
            t = len(calls)
            calls.append(t)
            x = obs.copy()
            hint = noisy if arm == "prior_wait_noise" else materials[j]
            if (
                arm == "prior"
                or (arm in ("prior_wait", "prior_wait_noise") and t < 4)
                or (arm == "prior_long" and t < 8)
            ):
                hint = MATERIALS[2]
            if (
                t >= 10
                or (arm == "nominal_wait" and t < 4)
                or (arm == "nominal_short" and t < 1)
            ):
                hint = MATERIALS[0]
            x[11:13] = [(hint[0] - 1.1) * 10, (hint[1] - 0.002) * 1000]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] + (-0.8 * x[2] + 0.43 * x[12])
            return u

        r = bank.run(case, choose(d, 0), policy)
        rows.append([int(r["ok"]), len(calls), r["spin"], r["speed"], r["guard"]])
    if materials[j] == MATERIALS[2] and len(arms) == 7:
        assert rows[0] == rows[1] == rows[3] == rows[6]
    return key, rows


if __name__ == "__main__":
    tasks = [
        (s, 28, "round", i, j) for s in SEEDS for j in [1, 2, 3] for i in range(11, 17)
    ]
    with Pool(18) as p:
        data = list(p.imap_unordered(job, tasks))
    write(OUT / "fallback.json", sorted(data))
