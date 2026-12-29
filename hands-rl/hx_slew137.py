"""Paired controller slew limits, with stepwise execution evidence."""

import gzip
import json
from multiprocessing import Pool

import numpy as np

from hx_closed136 import OFFSET, Feedback
from hx_limit import OUT, Adaptive, engine, p, prepare, shaped


class Slew(Feedback):
    def __init__(self, rate):
        super().__init__(OFFSET)
        self.rate = rate
        self.tape = []

    def adjust(self, e, i, q):
        prev = self.prev
        self.prev = None
        raw = super().adjust(e, i, q)
        diff = raw - prev if prev is not None else np.zeros_like(raw)
        out = prev + np.clip(diff, -self.rate, self.rate) if prev is not None else raw
        self.prev = out
        self.tape.append(
            [float(np.max(np.abs(diff))), float(np.max(np.abs(out - raw)))]
        )
        return out


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    arms = []
    try:
        for rate in (0.0045, 0.009):
            e.backend = Adaptive(c, 0.16)
            e.backend.soft = 3000
            ctrl = Slew(rate)
            r = ctrl.run(c)
            assert ctrl.called == len(ctrl.tape) == e.i - 300
            arms.append(
                [
                    rate,
                    r,
                    ctrl.tape,
                    np.c_[e.x[: e.i, 29:32], e.x[: e.i, 38:41]].tolist(),
                ]
            )
    finally:
        e.backend = None
    return c, arms


if __name__ == "__main__":
    shapes = ["round", "hex"]
    prepare([26, 30], shapes)
    cases = [
        (d, j, 137000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in (26, 30)
        for j in (0, 3)
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(4) as pool:
        rows = pool.map(run, cases, chunksize=1)
    (OUT / "slew137.json.gz").write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
