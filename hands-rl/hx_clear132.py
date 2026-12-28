"""Test extra thumb and index clearance under measured two-finger support."""

from multiprocessing import Pool

from hx_limit import OUT, Adaptive, Force, engine, p, prepare, shaped, write


class Clearance(Force):
    def __init__(self, extra):
        super().__init__()
        self.extra = extra
        self.applied = [0, 0, 0]
        self.called = 0

    def step(self, a, mode="policy"):
        self.e.adjust = self.adjust
        try:
            return super().step(a, mode)
        finally:
            self.e.adjust = None

    def adjust(self, e, i, q):
        self.called += 1
        if e.i >= 300 and e.turn < 20 and i < 180 and self.extra:
            f = e.x[e.i - 1, 29:32]
            for j in (0, 1):
                if self.free[i, j] > 0 and min(f[(j + 1) % 3], f[(j + 2) % 3]) > 0.16:
                    q = q + self.G[300 + i, :, j] * (
                        0.001 * self.extra * self.free[i, j]
                    )
                    self.applied[j] += 1
        return super().adjust(e, i, q)


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(28) if c[-1] == "round" else shaped(28, c[-1])
    rows = []
    try:
        for extra in (0.0, 1.2):
            e.backend = Adaptive(c, 0.16)
            e.backend.soft = 3000
            ctrl = Clearance(extra)
            r = ctrl.run(c)
            assert ctrl.called > 0
            rows.append([extra, ctrl.called, ctrl.applied, r])
    finally:
        e.backend = None
    return [c, rows]


if __name__ == "__main__":
    shapes = ["round", "fillet90", "hex"]
    prepare([28], shapes)
    cases = [
        (28, j, 131028000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for j in (0, 3)
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(3) as pool:
        write(OUT / "clear132.json", pool.map(run, cases, chunksize=1))
