"""Out-of-diameter test of a fixed four-call fallback. No material equals the prior."""

import sys
from functools import partial
from multiprocessing import Pool

from cg import write
from cg_refine import OUT
from hx_fallback import job as run

MATERIALS = ((1.2, 0.002),) + tuple(
    (1.2, k * 0.000001) for k in (2050, 2450, 2950, 3050)
)
ARMS = ("prior", "exact", "nominal_wait", "prior_wait")
job = partial(run, materials=MATERIALS, arms=ARMS)

if __name__ == "__main__":
    rank = int(sys.argv[1])
    assert rank in (0, 1)
    tasks = [
        (s, d, k, i, j)
        for i in range(30, 34)
        for j in range(1, 5)
        for s in (77, 88, 99, 110)
        for d in (26, 27, 29, 30)
        for k in ("round", "mild", "fillet90")
    ]
    with Pool(15) as pool:
        rows = list(pool.imap_unordered(job, tasks[rank::2]))
    write(OUT / f"external_{rank}.json", sorted(rows))
