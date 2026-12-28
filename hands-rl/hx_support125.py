"""Record actual fingertip normal forces for matched articulated closed-loop runs."""

import gzip
import json
from functools import partial
from multiprocessing import Pool

import numpy as np

import gx_contact
import hx_loop
from hx_limit import OUT, Adaptive, Force, engine, p, prepare, shaped


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    old = hx_loop.physics
    traces = []
    try:
        for bullet in (False, True):
            if bullet:
                hx_loop.physics = partial(gx_contact.physics, contact_damping=4.0)
                e.backend = Adaptive(c, 0.16)
                e.backend.soft = 3000
            ctrl = Force()
            z = ctrl.run(c)
            assert ctrl.e is e and e.i == z["steps"]
            force = e.x[: e.i, 29:32].copy()
            assert np.isclose(z["peak"], force.max())
            traces.append([z, force.tolist()])
    finally:
        e.backend = None
        hx_loop.physics = old
    return [c, traces]


if __name__ == "__main__":
    ds = [26, 28, 30]
    shapes = ["round", "fillet90", "hex"]
    prepare(ds, shapes)
    cases = [
        (d, j, 125000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in ds
        for j in (0, 3)
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(3) as pool:
        rows = pool.map(run, cases, chunksize=1)
    (OUT / "support125.json.gz").write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
