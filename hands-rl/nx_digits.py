"""Exploratory independent distal compression, feed and release offsets."""

import sys
from multiprocessing import Pool

import numpy as np

import bare
from cg import write
from nx_control import OUT, Trial, engine, plan, ref

original = ref


def job(x):
    d, v = x
    e = engine(d)
    e.m.body("stage").pos[:] = (
        np.array(bare.OFFSET) + np.array(plan(d, 3, "grid")[:3]) * 0.001 + [0, 0, 0.18]
    )
    base = original(d, 3, "grid").copy()
    a = np.array(v) * 0.001
    base["loop"] = bare.trajectory(
        e.m, e.t, pressure=a[:3], gap=a[3:6], rise=a[6:9], distance=v[9]
    )[1]
    base["pinch_gain"] = v[10]
    r = Trial(reference=base).run((d, 3, 7110000 + d, 20, "grid", "oracle"))
    return [v, r]


if __name__ == "__main__":
    d = int(sys.argv[1])
    engine(d)
    original(d, 3, "grid")
    rng = np.random.default_rng(d + 15)
    with Pool(14) as p:
        rows = p.map(
            job,
            [
                (d, v.tolist())
                for v in rng.uniform(
                    [0.1] * 3 + [0.65] * 3 + [-0.35] * 3 + [0.31, 5],
                    [0.42] * 3 + [1.3] * 3 + [0.75] * 3 + [0.34, 7.5],
                    (512, 11),
                )
            ],
            chunksize=2,
        )
    write(OUT / f"digits_{d}.json", rows)
    print(d, sum(r["ok"] for v, r in rows))
