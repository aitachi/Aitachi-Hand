"""Balanced endpoints with common physical seeds for every arm."""

import sys
from functools import lru_cache
from multiprocessing import Pool

from cg import write
from cg_core import actor
from nx_control import shaped
from rx_control import OUT, SHAPES, Servo, mapping


@lru_cache(None)
def policy(s):
    return actor((OUT / "long" if s < 0 else OUT) / f"pi_{abs(s)}.npz") if s else None


def one(job):
    c, mode, s = job
    return Servo(mode).run(c, policy(s))


def cases(ds, start=22500000):
    return [
        (d, j, start + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", shape)
        for d in ds
        for j in range(5)
        for k, shape in enumerate(SHAPES)
        for i in range(2)
    ]


def evaluate(ds, arms, prefix="main", workers=14):
    for d in ds:
        for j in range(5):
            mapping(d, j)
        for shape in SHAPES[1:]:
            shaped(d, shape)
    batch = cases(ds)
    if prefix == "delay":
        batch = [
            (*c[:3], lag, *c[4:])
            for c in cases(ds, 25500000)[::2]
            for lag in [0, 20, 60, 100]
        ]
    with Pool(workers) as pool:
        for mode, s in arms:
            rows = pool.map(one, [(c, mode, s) for c in batch], chunksize=2)
            write(OUT / f"{prefix}_{mode}_{s}.json", rows)
            print(
                mode,
                s,
                [sum(r["ok"] for r in rows if r["case"][-1] == k) for k in SHAPES],
                flush=True,
            )


if __name__ == "__main__":
    i = int(sys.argv[1])
    blocks = [
        [("full", 0), ("blind", 0), ("static", 0), ("passive", 0)],
        [("full", 11), ("full", 22), ("full", 33)],
    ]
    if i == 3:
        evaluate(range(25, 32), [("full", 0), ("full", 11)], "delay")
    elif i == 2:
        evaluate(range(25, 32), [("full", -s) for s in (11, 22, 33)], "long")
    else:
        evaluate(range(25, 32), blocks[i])
