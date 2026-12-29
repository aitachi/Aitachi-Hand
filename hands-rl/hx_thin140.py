"""Index clearance under dual support, with stepwise execution evidence."""

import gzip
import json
from multiprocessing import Pool

import numpy as np

from hx_closed136 import OFFSET, Feedback
from hx_limit import OUT, Adaptive, engine, p, prepare, shaped


class Slew(Feedback):
    def __init__(self, rate):
        super().__init__(OFFSET)
        self.extra = 0.75 if rate >= 0 else 0.0
        self.switches = rate
        self.rate = 0.0045
        self.tape = []

    def adjust(self, e, i, q):
        f = e.x[e.i - 1, 29:32]
        gate = (
            i < 180 and e.turn < 20 and min(f[0], f[2]) > 0.16 and self.free[i, 1] > 0
        )
        candidate = gate
        draw = self.rng.random()
        gate = gate and draw < 4003 / 4706
        incr = self.extra * self.free[i, 1] if gate else 0.0
        if incr:
            q = q + self.G[300 + i, :, 1] * (0.001 * incr)
        prev = self.prev
        self.prev = None
        raw = super().adjust(e, i, q)
        diff = raw - prev if prev is not None else np.zeros_like(raw)
        out = prev + np.clip(diff, -self.rate, self.rate) if prev is not None else raw
        self.prev = out
        self.tape.append(
            [
                int(gate),
                int(candidate),
                float(draw),
                float(incr),
                float(np.max(np.abs(diff))),
                float(np.max(np.abs(out - raw))),
            ]
        )
        return out


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    arms = []
    try:
        for rate in (1, 2, 3):
            e.backend = Adaptive(c, 0.16)
            e.backend.soft = 3000
            ctrl = Slew(rate)
            ctrl.rng = np.random.default_rng(c[2] + rate * 1000000)
            r = ctrl.run(c)
            assert ctrl.switches == max(rate, 0)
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
        (d, j, 140000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in (26, 30)
        for j in (0, 3)
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(4) as pool:
        rows = pool.map(run, cases, chunksize=1)
    (OUT / "thin140.json.gz").write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
