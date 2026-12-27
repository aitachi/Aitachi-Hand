"""Planar antipodal margin for two point contacts. A diagnostic only."""

from itertools import product

import mujoco as mj
import numpy as np

import bare
from cg import CACHE, OUT, POSES, PROBES, TRAIN, plant, read, write
from cg_core import feasible


def margin(d, p):
    m, t, _ = plant(d, p)
    loop = np.load(CACHE / f"{d}_{p}.npz")["loop"]
    data = mj.MjData(m)
    data.qpos[18] = 0.186
    angles = []
    for step in (30, 90, 150):
        data.qpos[:10] = loop[step]
        mj.mj_forward(m, data)
        dist, x = bare.contact(m, t, data)
        pair = np.argsort(dist)[:2]
        v = x[pair, :2]
        u = v / np.linalg.norm(v, axis=1, keepdims=True)
        angles.append(float(np.arccos(np.clip(u[0] @ u[1], -1, 1))))
    return angles


def run():
    rows = []
    for d, p in product(TRAIN, range(len(POSES))):
        angles = margin(d, p)
        need = float(np.tan((np.pi - min(angles)) / 2))
        for i, r in enumerate(read(OUT / f"scan_{d}_{p}.json")["rows"]):
            rows.append(
                {
                    "d": d,
                    "p": p,
                    "index": i,
                    "angles": angles,
                    "threshold": need,
                    "margin": PROBES[i][0] - need,
                    "support": feasible(r),
                    "passed": r["ok"],
                }
            )
    write(OUT / "mechanics.json", rows)


if __name__ == "__main__":
    run()
