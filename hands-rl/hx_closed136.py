"""Test a frozen gap correction in closed loop on two uncalibrated diameters."""

import gzip
import json
from multiprocessing import Pool

import mujoco as mj
import numpy as np

from hx_clear132 import Clearance
from hx_gap134 import Probe
from hx_limit import OUT, engine, p, prepare, shaped
from hx_track133 import projection

OFFSET = 0.96341585  # mm, two historical round cases at 28 mm


class Feedback(Clearance):
    def __init__(self, bias):
        super().__init__(0)
        self.bias = bias
        self.scratch136 = None
        self.commands = []

    def adjust(self, e, i, q):
        if self.bias is not None and e.turn < 20 and e.i >= 300 and i < 180:
            f = e.x[e.i - 1, 29:32]
            for j in (0, 1):
                if self.free[i, j] <= 0 or min(f[(j + 1) % 3], f[(j + 2) % 3]) <= 0.16:
                    continue
                if self.scratch136 is None:
                    self.scratch136 = mj.MjData(e.m)
                gap = projection(e, self.scratch136, e.x[e.i - 1, :23])[j, 2]
                delta = self.free[i, j] * np.clip(0.6 - (gap - self.bias), 0, 0.8)
                q = q + self.G[300 + i, :, j] * (0.001 * delta)
                self.commands.append([e.i, j, gap, self.free[i, j], delta])
        return super().adjust(e, i, q)


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    out = []
    try:
        for bias in (None, 0.0, OFFSET):
            e.backend = Probe(c, 0.16)
            e.backend.soft = 3000
            ctrl = Feedback(bias)
            r = ctrl.run(c)
            assert ctrl.called == r["steps"] - 300
            m = mj.MjData(e.m)
            sample = [
                [t, *d, *projection(e, m, e.x[t, :23])[:, 2]]
                for t, d in e.backend.dist.items()
            ]
            out.append([bias, r, ctrl.commands, sample, e.x[: e.i, 29:32].tolist()])
    finally:
        e.backend = None
    return c, out


if __name__ == "__main__":
    shapes = ["round", "hex"]
    prepare([26, 30], shapes)
    cases = [
        (d, j, 136000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in (26, 30)
        for j in (0, 3)
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(4) as pool:
        rows = pool.map(run, cases, chunksize=1)
    (OUT / "closed136.json.gz").write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
