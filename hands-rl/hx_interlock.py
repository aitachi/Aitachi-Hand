"""Interlock the whole joint release, including tangential sweep. Fixed time budget."""

from multiprocessing import Pool

import numpy as np

from hx_force import OUT, Force, prepare, write


class Lock(Force):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit
        self.stall = 0
        self.denied = 0

    def adjust(self, e, i, q):
        prior = self.prev
        out = super().adjust(e, i, q)
        if e.turn >= 20:
            return out
        k = (2 - i // 60) % 3
        js = (slice(0, 4), slice(4, 7), slice(7, 10))[k]
        if i % 60 == 0:
            self.stall = 0
        stable = e.x[e.i - 3 : e.i, 29:32][:, [(k + 1) % 3, (k + 2) % 3]].min()
        if i % 60 < 28 and stable < self.limit and prior is not None:
            out[js] = prior[js]
            self.stall += 1
            self.denied += 1
        if self.stall and i % 60 >= 28 and prior is not None and stable < self.limit:
            out[js] = prior[js]
            self.denied += 1
        if prior is not None:
            # High load takes priority over freezing the releasing finger.
            excess = np.clip(e.x[e.i - 1, 29:32] - 2.8, 0, 3)
            out += self.G[300 + i] @ (0.00009 * excess)
        return out


def job(c):
    rows = [Force().run(c)]
    for threshold in [0.05, 0.2, 0.5]:
        controller = Lock(threshold)
        r = controller.run(c)
        r["denied"] = controller.denied
        rows.append(r)
    return rows


if __name__ == "__main__":
    ds = range(25, 32)
    profiles = ["fillet65", "fillet30", "hex"]
    prepare(ds, profiles)
    batch = [
        (d, j, 68000000 + d * 10000 + j * 1000 + k * 10 + i, 20, "cal", "predict", s)
        for d in ds
        for j in range(5)
        for k, s in enumerate(profiles)
        for i in range(2)
    ]
    with Pool(16) as pool:
        rows = pool.map(job, batch, chunksize=1)
    write(OUT / "interlock.json", rows)
    print([sum(x["ok"] for x in v) for v in zip(*rows)])
