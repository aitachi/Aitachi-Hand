"""Optional fail-stop supervisor. Aborts stay in the denominator."""

import functools
import operator
from multiprocessing import Pool

import numpy as np

from cg import write
from cg_refine import OUT, TEST, TRAIN, actor, bank, cases, choose


class Halt(Exception):
    pass


class Monitor:
    def __init__(self):
        self.support = False
        self.air = False

    def __call__(self, i, x):
        if x[37] or x[29:32].max() >= 6:
            raise Halt("contact")
        if x[36]:
            if self.air:
                raise Halt("return")
            self.support = True
        elif self.support:
            self.air = True
        if self.air and (x[29:32] > 0.001).sum() < 2:
            raise Halt("support")
        if i > 300 and (not self.air or x[18] <= 0.182 or x[42] <= 0.97):
            raise Halt("pose")
        if i > 3960 and (
            np.linalg.norm(x[23:26]) >= 0.003 or np.linalg.norm(x[26:29]) >= 0.1
        ):
            raise Halt("hold")


def run(d):
    rows = []
    pi = actor(OUT / "joint_11.npz")

    def policy(obs):
        a = pi(obs).astype(float)
        a[2] = 0.3 * a[2] - 0.8 * obs[2] + 0.43 * obs[12]
        return a

    for c in cases("confirm"):
        if c[0] != d:
            continue
        e = bank.pool[d]
        e.monitor = Monitor()
        try:
            r = bank.run(c, choose(d, c[1]), policy)
            rows.append({"case": c, "ok": r["ok"], "steps": e.i, "reason": "end"})
        except Halt as err:
            rows.append({"case": c, "ok": False, "steps": e.i, "reason": str(err)})
    return rows


if __name__ == "__main__":
    for d in TRAIN + TEST:
        bank.reset((d, 0, 1), 14)
    with Pool(7) as pool:
        write(
            OUT / "monitor.json",
            functools.reduce(operator.iadd, pool.map(run, TRAIN + TEST), []),
        )
