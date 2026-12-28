"""Isolate radial contact geometry and closure before the first exchange."""

from multiprocessing import Pool

import numpy as np

from cg import write
from gx import OUT, prepare
from gx_order import Gait


class Pick(Gait):
    def offset(self, a):
        raw = super().offset(a)
        if len(a) != 300:
            return raw
        t = a % (np.pi / 3) - np.pi / 6
        radial = self.radius * (np.cos(np.pi / 6) / np.cos(t) - 1)
        return (
            raw
            + self.mix * (radial - raw)
            - 0.001 * self.bias * np.clip(np.arange(300)[:, None] / 90, 0, 1)
        )


def job(task):
    c, mix, bias = task
    g = Pick("cone_touch")
    g.mix = mix
    g.bias = bias
    r = g.run(c)
    x = g.e.x[:300]
    r["loaded"] = int((x[299, 29:32] > 0.001).sum())
    r["pre_peak"] = float(x[:, 29:32].max())
    return r


if __name__ == "__main__":
    ds = range(25, 32)
    prepare(ds, ["hex"])
    batch = [
        (d, j, 54000000 + 1000 * d + 10 * j + i, 20, "cal", "predict", "hex")
        for d in ds
        for j in range(5)
        for i in range(4)
    ]
    with Pool(16) as p:
        for m in [0, 0.5, 1]:
            for b in [0, 0.15, 0.3]:
                rows = p.map(job, [(c, m, b) for c in batch], chunksize=1)
                write(OUT / f"pick_{m}_{b}.json", rows)
                print(
                    m,
                    b,
                    sum(r["ok"] for r in rows),
                    sum(r["lift_height_mm"] > 2 for r in rows),
                    max(r["spin"] for r in rows),
                    flush=True,
                )
