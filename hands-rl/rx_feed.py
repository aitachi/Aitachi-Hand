"""Refine height feedback on the best advancing low-friction pose."""

from functools import lru_cache
from multiprocessing import Pool

import numpy as np

from cg import read
from rx_low import OUT, make, write


@lru_cache(None)
def model(d):
    v = max(read(OUT / f"low{d}.json"), key=lambda r: r[0])[1]
    e = make(d, 3, v)
    return e, e.loop, v


def job(t):
    d, v, seed = t
    e, loop, _x = model(d)
    e.loop = loop + e.rise * v[0] + v[1] * e.arc
    e.pinch_gain = v[2]
    o = e.reset(seed, jitter=0.00065, error=0.00018)
    for _ in range(20):
        z = np.clip(-v[3] * o[1], -4, 4)
        e.loop = loop + e.rise * (v[0] + z) + v[1] * e.arc
        o, _, done = e.step([0, 0, -1.45 * o[2]])
        if done:
            break
    return [d, v, e.result]


if __name__ == "__main__":
    rng = np.random.default_rng(887)
    for d in [30, 31]:
        model(d)
    with Pool(10) as p:
        jobs = [
            (d, v.tolist(), 23000000 + d)
            for d in [30, 31]
            for v in rng.uniform([0, -1.5, 4, 0.2], [12, 0.9, 8, 4], (320, 4))
        ]
        rows = p.map(job, jobs, chunksize=2)
        write(OUT / "feed.json", rows)
        print([(d, sum(r["ok"] for k, v, r in rows if k == d)) for d in [30, 31]])
