"""Repeat MuJoCo only. Exclude direct contact moments from diagnostics, never from dynamics."""

import mujoco as mj
import numpy as np

from cg import read, write
from hx_limit import OUT, Force, Pool, engine, shaped


def run(pair):
    out, _trace = pair
    c = tuple(out[0])
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    moment = np.zeros((180, 3))
    seen = []
    wrench = np.zeros(6)

    def monitor(index, row):
        t = index - 1
        if not 460 <= t < 640:
            return
        seen.append(t)
        for k, con in enumerate(e.d.contact):
            g, h = con.geom
            if e.m.geom_bodyid[g] == e.lid:
                g, sign = h, -1
            elif e.m.geom_bodyid[h] == e.lid:
                sign = 1
            else:
                continue
            if g not in e.t:
                continue
            mj.mj_contactForce(e.m, e.d, k, wrench)
            force = sign * (wrench[:3] @ con.frame.reshape(3, 3))
            dx, dy, _ = con.pos - e.d.xipos[e.lid]
            moment[t - 460, e.t.index(g)] += dx * force[1] - dy * force[0]

    assert getattr(e, "monitor", None) is None
    e.monitor = monitor
    try:
        r = Force().run(c)
    finally:
        e.monitor = None
    assert seen == list(range(460, 640))
    assert r["ok"] == out[1]["ok"] and r["spin"] == out[1]["spin"]
    return [
        c,
        float(moment.sum() * 0.002),
        float(abs(moment).sum() * 0.002),
        float(abs(moment.sum(1)).sum() * 0.002),
    ]


if __name__ == "__main__":
    with Pool(10) as p:
        rows = p.map(run, read(OUT / "impulse.json"))
    write(OUT / "point.json", rows)
