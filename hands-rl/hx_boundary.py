"""Assess waiting off the prior grid with held-out initial positions."""

from functools import partial
from multiprocessing import Pool

from cg import write
from cg_core import SEEDS
from cg_refine import OUT
from hx_fallback import job as evaluate

MATERIALS = ((1.2, 0.002),) + tuple(
    (1.2, k * 1e-6) for k in (2800, 2900, 2950, 3050, 3100, 3200)
)
ARMS = ["prior", "exact", "nominal_wait", "prior_wait"]


job = partial(evaluate, materials=MATERIALS, arms=ARMS)

if __name__ == "__main__":
    tasks = [
        (s, 28, "round", i, j)
        for s in SEEDS
        for j in range(1, 7)
        for i in range(17, 23)
    ]
    with Pool(18) as p:
        data = list(p.imap_unordered(job, tasks))
    write(OUT / "boundary.json", sorted(data))
