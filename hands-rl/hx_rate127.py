"""Articulated sensitivity to Bullet step and command hold at fixed planner cadence."""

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
        for sub, hold in ((1, 1), (1, 2), (2, 1), (2, 2)):
            loads = []
            hx_loop.physics = partial(
                gx_contact.physics, substeps=sub, hold=hold, loads=loads
            )
            e.backend = Adaptive(c, 0.16)
            e.backend.soft = 3000
            z = Force().run(c)
            assert len(loads) == z["steps"] * sub
            assert np.allclose(np.array(loads)[sub - 1 :: sub], e.x[: e.i, 29:32])
            traces.append([sub, hold, z, loads])
    finally:
        e.backend = None
        hx_loop.physics = old
    return [c, traces]


if __name__ == "__main__":
    shapes = ["round", "hex"]
    prepare([28], shapes)
    cases = [
        (28, j, 127028000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for j in (0, 3)
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(2) as pool:
        rows = pool.map(run, cases, chunksize=1)
    (OUT / "rate127.json.gz").write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
