"""Factorial reset ablations. Mask bits enable yaw, displacement and localization error."""

import sys
from functools import partial
from multiprocessing import Pool

import mujoco as mj
import numpy as np

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT, choose
from hx_sense import make

RHO = (2.1, 2.5, 2.9, 3.1)


def reset(self, seed, mask, jitter=0.00045, error=0.0):
    rng = np.random.default_rng(seed)
    d = self.d
    mj.mj_resetData(self.m, d)
    self.i = self.turn = 0
    self.angle = 0.0
    self.prev = rng.uniform(-np.pi, np.pi) if seed else 0.0
    if not mask & 1:
        self.prev = 0.0
    d.qpos[19:23] = [np.cos(self.prev / 2), 0, 0, np.sin(self.prev / 2)]
    d.qpos[16:18] = rng.uniform(-jitter, jitter, 2) if seed else 0.0
    self.error = rng.uniform(-error, error, 2)
    if not mask & 2:
        d.qpos[16:18] = 0
    if not mask & 4:
        self.error[:] = 0
    sensed = d.qpos[16:18] + self.error
    pre = self.pre + np.einsum("i,ijk->jk", sensed / 0.00045, self.shifts)
    d.qpos[:10] = pre[0] if self.fixed is None else self.pre[0]
    mj.mj_forward(self.m, d)
    self.advance(pre)
    self.start = self.x[299, 41]
    return self.obs()


def trial(key, masks=range(8)):
    s, d, k, i, j, base = key
    cg_core.FRICTION = tuple((1.2, v * 0.001) for v in RHO)
    # Each cached mesh retains simulator state. Bound memory per worker.
    if make.cache_info().currsize >= 3:
        make.cache_clear()
    bank = make(d, k)
    pi = actor(OUT / f"joint_{s}.npz")
    case = d, j, base + 100 * d + i

    def simulate(prior, delay):
        calls = []

        def control(obs):
            t = len(calls)
            calls.append(t)
            v = 2 if t >= 10 else prior if t < delay else RHO[j]
            x = obs.copy()
            x[11:13] = [1.0, v - 2.0]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] + (-0.8 * x[2] + 0.43 * x[12])
            return u

        res = bank.run(case, choose(d, 0), control)
        return [int(res["ok"]), len(calls), res["guard"]]

    if d not in bank.pool:
        bank.reset(case, choose(d, 0))
    e = bank.pool[d]
    results = []
    for mask in masks:
        e.reset = partial(reset, e, mask=mask)
        try:
            results.append(
                [
                    simulate(prior, delay)
                    for prior, delay in [(2.0, 4), (3.0, 4), (2.0, 0), (3.0, 10)]
                ]
            )
        finally:
            del e.reset
    return [key, results]


if __name__ == "__main__":
    rank = int(sys.argv[1])
    confirm = len(sys.argv) > 2 and sys.argv[2] == "confirm"
    tasks = [
        (s, d, "fillet90", i, j, base)
        for seeds, base, count in [
            ((33, 77), 119000000, 24) if confirm else ((55, 88), 116000000, 12),
        ]
        for s in seeds
        for d in (27, 28, 29)
        for i in range(count)
        for j in range(4)
    ]
    with Pool(10, maxtasksperchild=12) as pool:
        rows = pool.map(
            partial(trial, masks=(6, 7)) if confirm else trial,
            [k for k in tasks if k[3] % 2 == rank],
            chunksize=1,
        )
    write(OUT / (f"yaw_{rank}.json" if confirm else f"factor_{rank}.json"), rows)
