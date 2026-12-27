"""Finite design space and shared simulator for the ORCA study."""

import json

import mujoco as mj
import numpy as np

import bare
from roll import Engine as Prior

OUT = bare.HERE / "geometry"
CACHE = OUT / "plans"
TRAIN = (26, 28, 30)
TEST = (25, 27, 29, 31)
OBJECTS = TRAIN + TEST
# Diameter (mm) -> mass (g). Fixed height and shared inertia scaling rule.
MASS = {25: 1.9, 26: 2.2, 27: 3.2, 28: 2.5, 29: 2.3, 30: 3.0, 31: 3.6}
POSES = [(0.0, 0.0, 0.0), (3.0, -1.7, 0.5)] + [
    (x, y, z)
    for x in (1.5, 2.5, 3.5, 4.5)
    for y in (-3.0, -1.0, 1.0)
    for z in (-0.5, 1.0)
]
PROBES = [(1.2, 0.002), (1.0, 0.002), (1.2, 0.0015), (1.1, 0.003)]


def write(path, r):
    path.write_text(json.dumps(r, indent=1) + "\n")


def read(path):
    return json.loads(path.read_text())


def plant(diameter, pose, profile=None):
    shift = np.array(POSES[pose]) * 0.001
    m, t, a = bare.plant(np.array(bare.OFFSET) + shift, diameter * 0.0005, profile)
    lid = m.body("lid")
    lid.mass[0] = MASS[diameter] * 0.001
    r = diameter / 28
    lid.inertia[:] = (
        np.array([2.5e-7, 2.5e-7, 3.7e-7])
        * MASS[diameter]
        / 2.5
        * [(49 * r * r + 12) / 61, (49 * r * r + 12) / 61, r * r]
    )
    mj.mj_setConst(m, mj.MjData(m))
    return m, t, a


class Engine(Prior):
    def __init__(self, d, pose):
        def factory():
            return plant(d, pose)

        def planner(*args, **kw):
            return bare.trajectory(*args, rise=0.00015, **kw)

        bare.Engine.__init__(self, factory=factory, planner=planner)
        self.diameter = d
        self.pinch_gain = 6.5
        m, t = self.m, self.t
        self.rise = bare.trajectory(m, t, rise=0.00025)[1] - self.loop
        self.arc = bare.trajectory(m, t, rise=0.00015, distance=0.33)[1] - self.loop
        tmp = bare.pos(m, t, self.loop[0])
        tmp.qpos[18] = 0.186
        mj.mj_forward(m, tmp)
        self.local = np.einsum(
            "ijk,ij->ik",
            tmp.geom_xmat[t].reshape(3, 3, 3),
            bare.contact(m, t, tmp)[1] - tmp.geom_xpos[t],
        )
        self.ids = t + [m.geom("wall").id, self.tray]
        self.pose = pose
        self.nominal = m.body("stage").pos.copy() - np.asarray(POSES[pose]) * 0.001

    def configure(self, pose, mu, rho):
        if self.pose != pose:
            with np.load(CACHE / f"{self.diameter}_{pose}.npz") as archive:
                for key in archive.files:
                    setattr(self, key, archive[key])
            self.m.body("stage").pos[:] = (
                np.asarray(bare.OFFSET) + np.asarray(POSES[pose]) * 0.001
            )
            self.m.body("stage").pos[2] += 0.18
            self.pose = pose
        self.m.geom_friction[self.ids] = [mu, 0.0002, rho]
        self.mu, self.rho = mu, rho


def screen(d, p, plans_only=False):
    e = Engine(d, p)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE / f"{d}_{p}.npz",
        **{k: getattr(e, k) for k in ("pre", "shifts", "loop", "rise", "arc", "local")},
    )
    if plans_only or d not in TRAIN:
        return
    qs = np.vstack((e.pre, e.loop))
    bounds = e.m.jnt_range[:10]
    slack = float(np.minimum(qs - bounds[:, 0], bounds[:, 1] - qs).min())
    rows = []
    for i, (mu, rho) in enumerate(PROBES):
        e.configure(p, mu, rho)
        e.reset(510000 + 10 * d + i, error=0.00018)
        for _ in range(20):
            if e.step(np.zeros(3))[2]:
                break
        rows.append(e.result)
    write(OUT / f"scan_{d}_{p}.json", {"d": d, "p": p, "slack": slack, "rows": rows})
    print(d, p, sum(r["ok"] for r in rows), round(slack, 3), flush=True)


if __name__ == "__main__":
    import sys
    from multiprocessing import Pool

    ds = OBJECTS if "all" in sys.argv or "plans" in sys.argv else TRAIN
    with Pool(16) as pool:
        pool.starmap(
            screen,
            [(d, p, "plans" in sys.argv) for p in range(len(POSES)) for d in ds],
            chunksize=1,
        )
