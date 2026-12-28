"""Per-tip force integral with bounded radial rate and conditional support release."""

from itertools import product
from multiprocessing import Pool

import numpy as np

from cg import write
from gx import prepare
from hx import OUT, Guard


class Force(Guard):
    def __init__(self, target=1.45, kp=0.09, depth=0.25, lead=0):
        super().__init__(depth, lead)
        self.target = target
        self.kp = kp

    def reset(self, *args):
        o = super().reset(*args)
        self.prev = None
        self.load = np.zeros(3)
        return o

    def adjust(self, e, i, q):
        if e.i < 300:
            return q
        f = e.x[e.i - 1, 29:32]
        self.load = 0.5 * self.load + 0.5 * f
        hold = 1 - self.free[i] if e.turn < 20 else np.ones(3)
        if i % 60 < 25 and e.turn < 20:
            k = (2 - i // 60) % 3
            if min(self.load[(k + 1) % 3], self.load[(k + 2) % 3]) < 0.16:
                hold[k] = 1
                self.blocked += 1
        err = self.load - self.target
        self.relief = np.clip(
            self.relief * 0.965 + np.clip(self.kp * err, -0.12, 0.16) * hold, -1.0, 1.2
        ) * (0.83 + 0.17 * hold)
        self.vent += int(max(f) > 2)
        delta = self.relief + 0.06 * np.clip(f - 2, 0, 4)
        if e.turn < 20:
            delta -= 1.15 * (hold + self.free[i] - 1)
        out = q + self.G[300 + i] @ (0.001 * delta)
        if self.prev is not None:
            out = self.prev + np.clip(out - self.prev, -0.0045, 0.0045)
        self.prev = out
        return out


def screen(job):
    u, c = job
    r = Force(*u).run(c)
    return [
        r[k]
        for k in (
            "spin",
            "steps",
            "peak",
            "min_pairs",
            "upright",
            "ok",
            "blocked",
            "swaps",
        )
    ]


if __name__ == "__main__":
    prepare([28], ["hex"])
    OUT.mkdir(exist_ok=True)
    settings = list(
        product(
            [0.85, 1.45, 2.1], [0.025, 0.06, 0.12], [0.2, 0.5, 0.8], [-0.06, 0, 0.06]
        )
    )
    cases = [(28, 0, 62000100 + i, 20, "cal", "predict", "hex") for i in range(12)]
    with Pool(18) as p:
        rows = p.map(screen, [(u, c) for u in settings for c in cases], chunksize=1)
    write(OUT / "force.json", [settings, cases, rows])
    print(max(r[0] for r in rows))
