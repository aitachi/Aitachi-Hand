"""Articulated sensitivity to Bullet step and command hold at fixed planner cadence."""

import gzip
import json
from functools import partial
from multiprocessing import Pool

import numpy as np

import gx_contact
import hx_loop
from hx_limit import OUT, Adaptive, engine, p, prepare, shaped
from hx_support140 import Slew


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    old = hx_loop.physics
    traces = []
    try:
        for sub, hold, mode in (
            (s, h, m) for s in (1, 2) for h in (1, 2) for m in (0, 3)
        ):
            loads = []
            hx_loop.physics = partial(
                gx_contact.physics, substeps=sub, hold=hold, loads=loads
            )
            e.backend = Adaptive(c, 0.16)
            e.backend.soft = 3000
            ctrl = Slew(mode)
            z = ctrl.run(c)
            assert len(loads) == z["steps"] * sub
            assert np.allclose(np.array(loads)[sub - 1 :: sub], e.x[: e.i, 29:32])
            traces.append([sub, hold, mode, z, loads, [t[:2] for t in ctrl.tape]])
    finally:
        e.backend = None
        hx_loop.physics = old
    return [c, traces]


if __name__ == "__main__":
    shapes = ["round", "hex"]
    prepare([26, 30], shapes)
    cases = [
        (d, j, 141000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in (26, 30)
        for j in (0, 3)
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(8) as pool:
        rows = pool.map(run, cases, chunksize=1)
    (OUT / "clock141.json.gz").write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
