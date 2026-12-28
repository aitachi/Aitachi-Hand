"""Calibrate proxy compliance by friction class. Never optimize on the test starts."""

from multiprocessing import Pool
from pathlib import Path

import pybullet as p

from cg import write
from rx_bullet import replay, source
from rx_eval import SHAPES, cases, mapping, shaped

OUT = Path(__file__).resolve().parent / "five"
CONFIGS = [
    (0.00001, k, b, m, z, -1)
    for k, b, m, z in [
        (5000, 4, 0.015, 0.00008),
        (5000, 4, 0.008, 0.00012),
        (10000, 6, 0.015, 0.00008),
        (15000, 8, 0.025, 0.00004),
        (15000, 8, 0.015, 0.00012),
        (8000, 5, 0.025, 0.00012),
    ]
]


def objective(r, v):
    return (
        2 * r["ok"]
        + float(r["clear"])
        + 0.4 * (r["min_pairs"] >= 2)
        - min(1, abs(r["spin"] - v["spin"]) / 90)
        - min(1, abs(r["low_mm"] - v["low_mm"]) / 5)
        - min(0.5, abs(r["peak"] - v["peak"]) / 8)
    )


def work(job):
    c, ids = job
    v, e, q = source(c)
    p.connect(p.DIRECT)
    try:
        scores = {
            str(i): replay(e, c[1], c[2], q, CONFIGS[i], shape=c[-1])
            for i in sorted(set(ids))
        }
    finally:
        p.disconnect()
    return {"src": v, "results": scores}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for d in range(25, 32):
        for j in range(5):
            mapping(d, j)
        for s in SHAPES[1:]:
            shaped(d, s)
    with Pool(18) as pool:
        dev = [c for c in cases([26, 28, 30], 31000000)[::2] if c[-1] != "hex"]
        data = pool.map(work, [(c, range(len(CONFIGS))) for c in dev], chunksize=1)
        chosen = []
        for j in range(5):
            subset = [r for r in data if r["src"]["case"][1] == j]
            chosen.append(
                max(
                    range(len(CONFIGS)),
                    key=lambda i: sum(
                        objective(r["results"][str(i)], r["src"]) for r in subset
                    ),
                )
            )
        write(OUT / "development.json", {"choices": chosen, "data": data})
        print(chosen, flush=True)
        rows = pool.map(
            work,
            [(c, [0, chosen[c[1]]]) for c in cases(range(25, 32), 32000000)],
            chunksize=1,
        )
        write(OUT / "bullet.json", rows)
        print(len(rows), flush=True)
