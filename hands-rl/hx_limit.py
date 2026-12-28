"""Closed-loop adjustment of the motor torque cap using only Bullet force history."""

import numpy as np

from hx_torque import OUT, Force, Loop, Pool, engine, p, prepare, shaped, write


class Adaptive(Loop):
    def __init__(self, c, max_cap):
        super().__init__(c, 0)
        self.max_cap = max_cap
        self.gain.append(0.08)

    def __call__(self, e, u):
        if e.i:
            f = e.x[e.i - 1, 29:32]
            # Raise authority only when support weakens and the peak budget permits.
            change = -0.04 if max(f) > 3.2 else 0.01 if np.sort(f)[1] < 0.5 else 0.001
            self.gain[2] = float(np.clip(self.gain[2] + change, 0.065, self.max_cap))
        super().__call__(e, u)


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    out = [c]
    try:
        for cap in [0.12, 0.16, 0.2]:
            e.backend = Adaptive(c, cap)
            out.append(Force().run(c))
    finally:
        e.backend = None
    return out


if __name__ == "__main__":
    ds = [26, 28, 30]
    shapes = ["round", "fillet90", "hex"]
    prepare(ds, shapes)
    tasks = [
        (d, j, 67000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in ds
        for j in [0, 3]
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(14) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    write(OUT / "limit.json", rows)
    print([sum(r[k]["ok"] for r in rows) for k in [1, 2, 3]])
