"""Audit Bullet closest distance after a step versus scratch FK at the same state."""

from multiprocessing import Pool

import mujoco as mj
import numpy as np

from hx_clear132 import Clearance
from hx_limit import OUT, Adaptive, engine, p, prepare, shaped, write
from hx_track133 import projection


class Probe(Adaptive):
    def __call__(self, e, u):
        super().__call__(e, u)
        if e.i == 1:
            assert p.getNumBodies() == 3
            self.hand, self.stand, self.lid = [p.getBodyUniqueId(i) for i in range(3)]
            assert p.getNumJoints(self.hand) == 16
            self.tips = [
                int(np.flatnonzero(e.m.jnt_bodyid == e.m.geom_bodyid[g])[0])
                for g in e.t
            ]
            self.margins = [p.getDynamicsInfo(self.hand, j)[-1] for j in self.tips] + [
                p.getDynamicsInfo(self.lid, -1)[-1]
            ]
            self.dist = {}
        if 300 < e.i <= 3900 and e.i % 5 == 1:
            self.dist[e.i - 1] = [
                1000
                * min(
                    (
                        c[8]
                        for c in p.getClosestPoints(
                            self.lid, self.hand, 0.02, linkIndexB=j
                        )
                    ),
                    default=0.02,
                )
                for j in self.tips
            ]


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(28) if c[-1] == "round" else shaped(28, c[-1])
    try:
        probe = Probe(c, 0.16)
        probe.soft = 3000
        e.backend = probe
        ctrl = Clearance(0)
        r = ctrl.run(c)
        data = mj.MjData(e.m)
        rows = []
        for t, d in probe.dist.items():
            x = e.x[t]
            dist = projection(e, data, x[:23])[:, 2]
            rows.append([t, *d, *dist, *x[29:32], *ctrl.free[(t - 300) % 180]])
        return [c, r, probe.margins, rows]
    finally:
        e.backend = None


if __name__ == "__main__":
    shapes = ["round", "fillet90", "hex"]
    prepare([28], shapes)
    cases = [
        (28, j, 133028000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for j in (0, 3)
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(5) as pool:
        write(OUT / "gap134.json", pool.map(run, cases, chunksize=1))
