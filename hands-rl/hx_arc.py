"""Offline privileged multistart trajectory search. Never counted in policy results."""

import copy
from multiprocessing import Pool

import numpy as np

from hx import OUT, Guard


class Arc(Guard):
    def step(self, a, mode="policy"):
        base = self.nom
        self.nom = base + self.extra * self.e.arc
        try:
            return super().step(a, mode)
        finally:
            self.nom = base


import bare
from cg import write
from gx import prepare


def search(seed):
    c = (28, 0, seed, 20, "cal", "predict", "hex")
    rng = np.random.default_rng(seed)
    g = Arc()
    g.loss = 0.0
    g.reset(*c)
    e = g.e
    schedule = []
    for step in range(20):
        candidates = []
        start = e.i
        initial = e.d
        snap = vars(g).copy()
        for _ in range(24):
            e.d = copy.copy(initial)
            e.turn = step
            e.i = start
            e.angle = np.radians(e.x[start - 1, 41])
            e.prev = g.yaw + e.angle
            vars(g).update(snap)
            g.extra = rng.uniform(0, 13)
            g.depth = rng.uniform(0.18, 0.8)
            g.lead = rng.uniform(-0.09, 0.07)
            g.force = rng.uniform(0.01, 0.09)
            g.low = rng.uniform(0, 0.55)
            action = rng.uniform(-1, 1, 3)
            _, _, done = g.step(action)
            block = e.x[start : start + 180]
            spin = block[-1, 41] - e.x[299, 41]
            pairs = ((block[:, 29:32] > 0.001).sum(1) < 2).sum()
            force = block[:, 29:32].max()
            cost = 200 * (done and step != 19) + 1000 * bool(
                done and not e.result["ok"] and step == 19
            )
            cost += (
                min(25, pairs) * 0.45
                + max(0, force - 5) * 0.8
                + abs(spin - 18.25 * (step + 1)) * 1.5
            )
            cost += 1000 * np.linalg.norm(block[-1, 16:19] - [0, 0, 0.186]) + 100 * (
                1 - block[-1, 42]
            )
            candidates.append(
                (
                    cost,
                    done,
                    e.d,
                    e.x[start : e.i].copy(),
                    vars(g).copy(),
                    [g.depth, g.lead, g.force, g.low, g.extra, *action],
                )
            )
        _, done, e.d, rows, state, param = min(candidates, key=lambda v: v[0])
        vars(g).update(state)
        schedule.append(param)
        e.i = start + len(rows)
        e.x[start : e.i] = rows
        if done:
            break
    result = bare.score(e.x[: e.i])
    return dict(case=c, schedule=schedule, **result)


if __name__ == "__main__":
    prepare([28], ["hex"])
    with Pool(14) as pool:
        rows = pool.map(search, range(64000100, 64000128), chunksize=1)
    write(OUT / "arc.json", rows)
    print(max(r["spin"] for r in rows), sum(r["ok"] for r in rows))
