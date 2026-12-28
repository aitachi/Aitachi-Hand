"""Articulated Bullet feedback loop. MuJoCo provides only kinematics and bias."""

import sys
from multiprocessing import Pool

import mujoco as mj
import numpy as np
import pybullet as p

from cg import read, write
from gx import OUT as OLD
from gx import prepare
from gx_contact import physics
from hx import OUT, Guard
from hx_force import Force
from nx_control import engine, shaped


class Loop:
    def __init__(self, case, soft):
        self.case = case
        self.soft = soft
        self.gain = read(OLD / "rig.json")["gains"]

    def __call__(self, e, u):
        if e.i == 0:
            self.sim = physics(e, self.case, self.gain, self.soft)
            next(self.sim)
        row, vel = self.sim.send(np.r_[u, np.zeros(6)])
        e.x[e.i] = row
        e.i += 1
        d = e.d
        d.qpos[:] = row[:23]
        d.qvel[:16] = vel
        d.qvel[16:19] = row[23:26]
        mj.mj_kinematics(e.m, d)
        mj.mj_comPos(e.m, d)
        mj.mj_comVel(e.m, d)
        mj.mj_rne(e.m, d, 0, d.qfrc_bias)
        mj.mj_camlight(e.m, d)
        mj.mj_fwdPosition(e.m, d)


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    method = Force if "force" in sys.argv else Guard
    out = [c, method().run(c)]
    try:
        for soft in [0, 3000]:
            e.backend = Loop(c, soft)
            out.append(method().run(c))
    finally:
        e.backend = None
    return out


if __name__ == "__main__":
    ds = [25, 26, 28, 30, 31]
    shapes = ["round", "oval", "fillet90", "fillet65", "hex"]
    prepare(ds, shapes)
    tasks = [
        (d, j, 65000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in ds
        for j in [0, 3]
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    OUT.mkdir(exist_ok=True)
    with Pool(12) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    write(OUT / ("closed_force.json" if "force" in sys.argv else "closed.json"), rows)
    print([sum(r[k]["ok"] for r in rows) for k in [1, 2, 3]])
