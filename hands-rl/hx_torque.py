"""Exploratory motor torque caps on a disjoint Bullet panel."""

from multiprocessing import Pool

import pybullet as p

from cg import write
from hx_loop import OUT, Force, Loop, engine, prepare, shaped


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    out = [c]
    try:
        for cap in [1.0, 0.2, 0.08, 0.04]:
            e.backend = Loop(c, 0)
            e.backend.gain.append(cap)
            out.append(Force().run(c))
    finally:
        e.backend = None
    return out


if __name__ == "__main__":
    ds = [26, 28, 30]
    shapes = ["round", "fillet90", "hex"]
    prepare(ds, shapes)
    tasks = [
        (d, j, 67000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in ds
        for j in [0, 3]
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(14) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    write(OUT / "torque.json", rows)
    print([sum(r[k]["ok"] for r in rows) for k in [1, 2, 3, 4]])
