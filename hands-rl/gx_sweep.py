"""New placements, pregrasp fixed at the exact radial boundary."""

from multiprocessing import Pool

import numpy as np

from cg import write
from gx import OUT, prepare
from gx_pick import Pick


class Sweep(Pick):
    def offset(self, a):
        raw = super().offset(a)
        if len(a) == 300:
            return raw
        t = a % (np.pi / 3) - np.pi / 6
        radial = self.radius * (np.cos(np.pi / 6) / np.cos(t) - 1)
        return raw + self.fraction * (radial - raw) - self.sustain * 0.001


def task(args):
    c, f, b = args
    g = Sweep("cone_touch")
    g.mix = 1
    g.bias = 0
    g.fraction = f
    g.sustain = b
    return g.run(c)


if __name__ == "__main__":
    ds = range(25, 32)
    prepare(ds, ["hex"])
    batch = [
        (d, j, 55000000 + 1000 * d + 10 * j + i, 20, "cal", "predict", "hex")
        for d in ds
        for j in range(5)
        for i in range(4)
    ]
    with Pool(16) as pool:
        for f in [0, 0.5, 1]:
            for b in [0, 0.12, 0.24]:
                rows = pool.map(task, [(c, f, b) for c in batch], chunksize=1)
                write(OUT / f"sweep_{f}_{b}.json", rows)
                print(
                    f,
                    b,
                    sum(r["ok"] for r in rows),
                    sum(r["spin"] >= 60 for r in rows),
                    max(r["spin"] for r in rows),
                    flush=True,
                )
