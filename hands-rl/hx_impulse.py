"""Paired disjoint cross-engine panel."""

from functools import partial

import gx_contact
import hx_loop
from hx_limit import OUT, Adaptive, Force, Pool, engine, p, prepare, shaped, write


def trace(e):
    # Signed and absolute fingertip angular impulse around the vertical cap axis.
    data = []
    for x in (e.x[460:640], e.x[640 : e.i]):
        t = x[:, 32:35]
        data.append(
            [
                len(t),
                *(0.002 * t.sum(0)).tolist(),
                0.002 * abs(t).sum(),
                0.002 * abs(t.sum(1)).sum(),
                int(((x[:, 29:32] > 0.001).sum(1) >= 2).sum()),
            ]
        )
    return data


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    out = [c, Force().run(c)]
    traces = [trace(e)]
    original = hx_loop.physics
    try:
        for soft in (1000, 3000):
            for damping in (1.0, 4.0):
                hx_loop.physics = partial(gx_contact.physics, contact_damping=damping)
                e.backend = Adaptive(c, 0.16)
                e.backend.soft = soft
                out.append(Force().run(c))
                traces.append(trace(e))
    finally:
        hx_loop.physics = original
        e.backend = None
    return out, traces


if __name__ == "__main__":
    ds = [26, 28, 30]
    shapes = ["round", "fillet90", "hex"]
    prepare(ds, shapes)
    tasks = [
        (d, j, 108000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in ds
        for j in [0, 3]
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(12) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    write(OUT / "impulse.json", rows)
    print([sum(r[0][k]["ok"] for r in rows) for k in [1, 2, 3, 4, 5]])
