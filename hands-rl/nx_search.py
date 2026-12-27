"""Continuous per-SKU mounting and stroke search, calibration data only."""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cg import POSES, Engine, write
from cg_core import FRICTION, quality

OUT = Path(__file__).resolve().parent / "transfer"
BASE = [
    [14, 9, 19, 19, 17],
    [14, 9, 19, 19, 19],
    [14, 9, 25, 25, 19],
    [23, 9, 25, 25, 19],
    [21, 15, 25, 25, 25],
    [21, 15, 21, 25, 25],
    [9, 15, 9, 14, 25],
]


def make(d, j, v):
    POSES[0] = tuple(v[:3])
    e = Engine(d, 0)
    e.configure(0, *FRICTION[j])
    e.loop = e.loop + v[3] * e.arc
    e.pinch_gain = v[4]
    return e


def job(t):
    d, j, v, g = t
    try:
        e = make(d, j, v)
    except (ValueError, AssertionError, np.linalg.LinAlgError):
        return [-10, []]
    q = np.vstack([e.pre, e.loop])
    b = e.m.jnt_range[:10]
    slack = float(np.minimum(q - b[:, 0], b[:, 1] - q).min())
    rows = []
    for k in range(2):
        o = e.reset(
            910000 + d * 100 + j * 10 + 2 * g + k, jitter=0.00065, error=0.00018
        )
        for _ in range(20):
            u = np.clip(
                [-0.35 * o[1], 0, -1.45 * o[2] + 0.43 * (e.rho - 0.002) * 1000], -1, 1
            )
            o, _r, done = e.step(u)
            if done:
                break
        rows.append(e.result)
    val = sum(
        quality(r)
        + 0.15 * r["min_pairs"]
        + 0.1 * r["clear"]
        - 0.001 * min(300, abs(r["spin"] - 365))
        for r in rows
    )
    return [float(val - 5 * (slack < 0.01)), rows]


def search(i):
    OUT.mkdir(exist_ok=True)
    cells = [
        (d, j) for d in range(25, 32) for j in range(5) if (5 * (d - 25) + j) % 3 == i
    ]
    rng = np.random.default_rng(345 + i)
    centers = {(d, j): np.array([*POSES[BASE[d - 25][j]], 0.0, 6.5]) for d, j in cells}
    history = {c: [] for c in cells}
    with Pool(19) as pool:
        for g in range(3):
            tasks = []
            for (d, j), c in centers.items():
                samples = (
                    c
                    + rng.normal(size=(12, 5)) * [0.65, 0.64, 0.72, 0.9, 0.55] * 0.62**g
                )
                samples[0] = c
                if g == 0:
                    samples[1] = [3.5 + 0.46 * (d - 26), 1, 1, 0, 6.5]
                    samples[2] = [3.5 + 0.46 * (d - 26), 1, -0.5, 0.65, 6.3]
                else:
                    samples[1] = max(history[d, j], key=lambda a: a[0])[1]
                for v in samples.clip([0.6, -3.5, -2, -2, 5], [6.8, 3, 2.5, 3, 7.8]):
                    tasks.append((d, j, v.tolist(), g))
            for (d, j, v, _), (score, rows) in zip(
                tasks, pool.map(job, tasks, chunksize=1)
            ):
                history[d, j].append([score, v, rows])
            for c, h in history.items():
                centers[c] = np.mean(
                    [
                        r[1]
                        for r in sorted(h[-12:], reverse=True, key=lambda r: r[0])[:3]
                    ],
                    0,
                )
                write(OUT / f"search_{c[0]}_{c[1]}.json", h)
            print(
                g,
                [(c, round(max(a[0] for a in h), 2)) for c, h in history.items()],
                flush=True,
            )


if __name__ == "__main__":
    search(int(sys.argv[1]))
