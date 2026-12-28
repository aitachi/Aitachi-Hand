"""Fit low-friction mounting and feed together, independent of test offsets."""

from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cg_core import quality
from nx_search import make, write

OUT = Path(__file__).resolve().parent / "profile"


def run(t):
    d, v, seed = t
    try:
        e = make(d, 3, v)
    except (ValueError, AssertionError, np.linalg.LinAlgError):
        return [-9, v, None]
    e.loop += v[5] * e.rise
    o = e.reset(seed, jitter=0.00065, error=0.00018)
    for _ in range(20):
        o, _, done = e.step([-0.35 * o[1], 0, -1.45 * o[2]])
        if done:
            break
    r = e.result
    score = (
        quality(r)
        + 0.1 * r["min_pairs"]
        + 0.1 * r["clear"]
        + 0.5 * r["steps"] / 4060
        - 0.02 * min(r["peak"], 10)
        - 0.0005 * abs(365 - r["spin"])
    )
    return [score, v, r]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(857)
    with Pool(12, maxtasksperchild=16) as p:
        for d in [30, 31]:
            center = np.array([6.1, 2.6, 1.3, 0, 4.4, 6.0])
            h = []
            for i in range(4):
                vs = (
                    center
                    + rng.normal(size=(48, 6)) * [1.3, 1.5, 2.5, 1, 1.3, 5] * 0.72**i
                )
                vs = vs.clip([1, -3, -5, -2, 2, -1], [10, 7, 6, 3, 8, 20])
                if not i:
                    vs[:12, :3] = [6.1243, 2.6558, 1.3338]
                rows = p.map(
                    run,
                    [(d, v.tolist(), 21600000 + d * 10 + i) for v in vs],
                    chunksize=1,
                )
                h.extend(rows)
                best = sorted(h, key=lambda r: r[0], reverse=True)
                center = np.mean([a[1] for a in best[:5]], axis=0)
                write(OUT / f"low{d}.json", h)
                print(d, i, best[0][:2], flush=True)
