"""Indentation, vertical feed and amplitude around native circular grips."""

from multiprocessing import Pool

import numpy as np

from cg import write
from nx_control import Trial
from rx_control import OUT, Servo, mapping


class Trim(Servo):
    def __init__(self, v):
        super().__init__()
        self.indent, self.up, self.force, self.amp = v

    def offset(self, angles):
        return np.full_like(angles, -self.indent * 0.001)

    def step(self, a, mode="policy"):
        self.e.pinch_gain = self.force
        self.e.loop = (
            self.nom
            + self.up * self.e.rise
            + self.amp * self.e.arc
            + np.einsum("ijk,ik->ij", self.G[300:], self.offset(self.theta[300:]))
        )
        return Trial.step(self, a, mode)


def test(t):
    d, v, i = t
    return Trim(v).run((d, 3, i, 20, "cal", "predict", "round"))


if __name__ == "__main__":
    rng = np.random.default_rng(535)
    for d in (30, 31):
        mapping(d, 3)
    with Pool(14) as p:
        for d in (30, 31):
            candidates = rng.uniform(
                [-0.10, -1, 3.2, -1], [0.22, 9, 8.5, 1.6], (384, 4)
            ).tolist()
            values = p.map(
                test, [(d, v, 25200000 + d) for v in candidates], chunksize=2
            )
            best = sorted(
                zip(candidates, values),
                key=lambda a: (a[1]["ok"], a[1]["steps"], -abs(a[1]["spin"] - 365)),
                reverse=True,
            )
            val = [
                p.map(test, [(d, v, 25300000 + d * 100 + i) for i in range(12)])
                for v, r in best[:4]
            ]
            write(OUT / f"trim{d}.json", {"rank": best, "validation": val})
            print(
                d,
                sum(r["ok"] for r in values),
                [sum(r["ok"] for r in a) for a in val],
                flush=True,
            )
