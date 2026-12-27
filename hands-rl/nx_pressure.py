"""Search release and indentation for high-slip cells."""

from multiprocessing import Pool

import numpy as np

import bare
from cg import write
from nx_control import OUT, Trial, engine, plan, ref

original = ref


def variant(d, values):
    v = plan(d, 3, "grid")
    e = engine(d)
    e.m.body("stage").pos[:] = (
        np.array(bare.OFFSET) + np.array(v[:3]) * 0.001 + [0, 0, 0.18]
    )
    base = original(d, 3, "grid").copy()
    press, gap, rise, gain = values
    base["loop"] = bare.trajectory(
        e.m, e.t, pressure=press * 0.001, gap=gap * 0.001, rise=rise * 0.001
    )[1]
    base["pinch_gain"] = gain
    return base


def job(x):
    d, v = x
    params = variant(d, v)
    r = Trial(reference=params).run((d, 3, 2010000 + d, 20, "grid", "oracle"))
    return d, v, r


if __name__ == "__main__":
    for d in [30, 31]:
        engine(d)
        original(d, 3, "grid")
    rng = np.random.default_rng(14)
    with Pool(14) as p:
        rows = p.map(
            job,
            [
                (d, v.tolist())
                for d in [30, 31]
                for v in rng.uniform(
                    [0.12, 0.45, 0.05, 4.5], [0.65, 1.45, 1.7, 8], (256, 4)
                )
            ],
            chunksize=2,
        )
    write(OUT / "pressure.json", rows)
    for d in [30, 31]:
        print(d, sum(r["ok"] for k, v, r in rows if k == d))
