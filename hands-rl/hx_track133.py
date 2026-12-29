"""Offline common-geometry projection of commands and measured joints."""

import gzip
import json
from multiprocessing import Pool

import mujoco as mj
import numpy as np

from hx_clear132 import Clearance
from hx_limit import OUT, Adaptive, engine, p, prepare, shaped


def projection(e, mdata, q):
    mdata.qpos[:] = q
    mj.mj_fwdPosition(e.m, mdata)
    tips = e.t
    sites = mdata.geom_xpos[tips] + np.einsum(
        "ijk,ik->ij", mdata.geom_xmat[tips].reshape(3, 3, 3), e.local
    )
    dist = [
        mj.mj_geomDistance(e.m, mdata, g, e.ids[3], 0.02, None) * 1000 for g in tips
    ]
    return np.c_[sites[:, :2] * 1000, dist]


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(28) if c[-1] == "round" else shaped(28, c[-1])
    results = []
    try:
        for bullet in (False, True):
            if bullet:
                e.backend = Adaptive(c, 0.16)
                e.backend.soft = 3000
            ctrl = Clearance(0)
            r = ctrl.run(c)
            assert ctrl.called == r["steps"] - 300
            data = mj.MjData(e.m)
            rows = []
            for t in range(300, min(e.i, 3900)):
                x = e.x[t]
                q = x[:23].copy()
                measured = projection(e, data, q)
                q[:10] = e.command[t]
                target = projection(e, data, q)
                rows.append(
                    np.c_[
                        ctrl.free[(t - 300) % 180], x[29:32], target, measured
                    ].tolist()
                )
            results.append([r, rows])
    finally:
        e.backend = None
    return [c, results]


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
        rows = pool.map(run, cases, chunksize=1)
    (OUT / "track133.json.gz").write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
