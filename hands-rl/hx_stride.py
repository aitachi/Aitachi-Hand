"""Exploratory fixed stride increases on a fresh matched panel."""

from hx_interlock import OUT, Lock, Pool, prepare, write


class Stride(Lock):
    def step(self, a, mode="policy"):
        base = self.nom
        self.nom = base + self.gain * self.e.arc
        try:
            return super().step(a, mode)
        finally:
            self.nom = base


def run(c):
    rows = []
    for gain in (0, 3, 6, 9):
        g = Stride(0.2)
        g.gain = gain
        rows.append(g.run(c))
    return rows


if __name__ == "__main__":
    ds = range(25, 32)
    shapes = ["fillet65", "fillet30", "hex"]
    prepare(ds, shapes)
    tasks = [
        (d, j, 70000000 + d * 10000 + j * 1000 + k * 10 + i, 20, "cal", "predict", a)
        for d in ds
        for j in range(5)
        for k, a in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(18) as p:
        rows = p.map(run, tasks, chunksize=1)
    write(OUT / "stride.json", rows)
    print([sum(r["ok"] for r in v) for v in zip(*rows)])
