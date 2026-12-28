"""Paired disjoint cross-engine panel."""

from functools import partial

import mujoco as mj
import numpy as np

import gx_contact
import hx_loop
from hx_limit import OUT, Adaptive, Force, Pool, engine, p, prepare, shaped, write


def trace(e, torque):
    x = e.x[: e.i]

    def window(start):
        t = torque[start : start + 40]
        return [
            float(0.002 * t.sum()),
            float(0.002 * abs(t).sum()),
            float(x[start + 39, 41] - x[start - 1, 41]),
        ]

    fixed = [window(460), window(500)]
    for t in range(300, min(3900, e.i - 39)):
        for finger in range(3):
            if (
                (x[t - 5 : t, 29 + finger] > 0.001).all()
                and (x[t : t + 5, 29 + finger] < 1e-6).all()
                and ((x[t : t + 5, 29:32] > 0.001).sum(1) >= 2).all()
            ):
                return [fixed, t, finger, window(t - 40), window(t)]
    return [fixed, None, None, None, None]


def run(c, decompose=False):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    moment = np.zeros((4060, 3))
    normal = np.zeros_like(moment) if decompose else None
    parts = []

    def summarize(torque, event):
        if event[1] is None:
            return None
        i = event[1]
        n = normal[i : i + 40]
        shear = torque[i : i + 40] - n
        values = [float(0.002 * a.sum()) for a in (n, shear)]
        assert np.isclose(sum(values), event[4][0], atol=1e-12, rtol=0)
        return values

    seen = []
    wrench = np.zeros(6)

    def monitor(index, row):
        t = index - 1
        if t < 260:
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
            moment[t, e.t.index(g)] += dx * force[1] - dy * force[0]
            if decompose:
                n = sign * wrench[0] * con.frame.reshape(3, 3)[0]
                normal[t, e.t.index(g)] += dx * n[1] - dy * n[0]

    assert getattr(e, "monitor", None) is None
    e.monitor = monitor
    try:
        r = Force().run(c)
    finally:
        e.monitor = None
    assert seen == list(range(260, e.i))
    out = [c, r]
    traces = [trace(e, moment)]
    if decompose:
        parts.append(summarize(moment, traces[-1]))
    original = hx_loop.physics
    try:
        for soft in (1000, 3000):
            for damping in (1.0, 4.0):
                if decompose:
                    normal.fill(0)
                hx_loop.physics = partial(
                    gx_contact.physics, contact_damping=damping, normal_trace=normal
                )
                e.backend = Adaptive(c, 0.16)
                e.backend.soft = soft
                out.append(Force().run(c))
                traces.append(trace(e, e.x[:, 32:35]))
                if decompose:
                    parts.append(summarize(e.x[:, 32:35], traces[-1]))
    finally:
        hx_loop.physics = original
        e.backend = None
    return (out, traces, parts) if decompose else (out, traces)


if __name__ == "__main__":
    ds = [26, 28, 30]
    shapes = ["round", "fillet90", "hex"]
    prepare(ds, shapes)
    tasks = [
        (d, j, 110000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in ds
        for j in [0, 3]
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(8) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    write(OUT / "release.json", rows)
    print([sum(r[0][k]["ok"] for r in rows) for k in [1, 2, 3, 4, 5]])
