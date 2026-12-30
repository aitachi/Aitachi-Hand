"""ORCA command projection using a one-step simulation clone. Real state only evolves via mj_step."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "triage"))
from profile_hand import Pool, json, make, matrix, mj, np, test


from grip import bare, cg_core, lru_cache


@lru_cache(None)
def tangent():
    e = cg_core.Engine(28, 23)
    m = e.m
    d = mj.MjData(m)
    angles = []
    gains = []
    for i, u in enumerate(np.vstack((e.pre, e.loop))):
        d.qpos[:10] = u
        d.qpos[18] = 0.18 + 0.006 * np.clip((i - 90) / 160, 0, 1)
        mj.mj_forward(m, d)
        points = bare.contact(m, e.t, d)[1]
        J = np.empty((9, m.nv))
        for k, g in enumerate(e.t):
            mj.mj_jac(m, d, J[3 * k : 3 * k + 3], None, points[k], m.geom_bodyid[g])
        a = np.arctan2(points[:, 1], points[:, 0])
        B = np.zeros((9, 3))
        for k in range(3):
            B[3 * k : 3 * k + 2, k] = [-np.sin(a[k]), np.cos(a[k])]
        j = J[:, :10]
        angles.append(a)
        gains.append(j.T @ np.linalg.solve(j @ j.T + np.eye(9) * 1e-7, B))
    return np.array(angles), np.array(gains)


def trial(args):
    seed, i, j, mode, alpha, cut, *control = args
    amp, damping = control
    stroke, pinch, gap = 0, 1, 0.35
    ang, tan = tangent()
    e = make(28, "hex").pool[28]
    old = mj.mj_step
    sim = mj.MjData(e.m)
    gain = matrix()[1]
    f = np.zeros(6)
    touched = [0, 0]
    last = [None]

    def step(m, d, *extra, **kw):
        if d is not e.d or (e.i < 65 and mode != 3) or not mode:
            return old(m, d, *extra, **kw)
        ids = e.a[:10]
        ix = e.i if e.i < 300 else 300 + (e.i - 300) % 180
        ctrl = d.ctrl[ids].copy()
        if 300 <= e.i < 3900:
            phase = ((ix - 300) / 180 + np.arange(3) / 3) % 1
            ramp = np.where(
                phase < 0.72, phase / 0.72 - 0.5, 0.5 - (phase - 0.72) / 0.28
            )
            delta = ang[ix]
            drift = np.c_[-np.sin(delta), np.cos(delta)] @ (
                d.qpos[16:18] + 0.01 * d.qvel[-6:-4]
            )
            spin = e.x[e.i - 1, 41]
            scale = np.clip((362 - spin) / 40, 0, 1)
            ctrl += tan[ix] @ (
                amp * 0.001 * scale * ramp - damping * drift.clip(-0.001, 0.001)
            )
        if last[0] is not None and e.i > 65:
            ctrl = last[0] + alpha * (ctrl - last[0])
        last[0] = ctrl

        def predict(u):
            mj.mj_copyData(sim, m, d)
            sim.ctrl[ids] = u
            old(m, sim)
            loads = np.zeros(3)
            for k, c in enumerate(sim.contact):
                g, h = c.geom
                if m.geom_bodyid[g] == e.lid:
                    g, h = h, g
                if m.geom_bodyid[h] == e.lid and g in e.t:
                    mj.mj_contactForce(m, sim, k, f)
                    loads[e.t.index(g)] += f[0]
            return loads

        if cut:

            def cost(x):
                return (
                    100 * max(x.max() - 5.85, 0)
                    + max(x.max() - cut, 0)
                    + 3 * max(0.03 - np.sort(x)[1], 0)
                )

            loads = predict(ctrl)
            if loads.max() > cut or (
                mode >= 2 and e.i > 300 and np.sort(loads)[1] < 0.03
            ):
                start = cost(loads)
                best = ctrl
                score = start
                direction = np.clip(loads - cut, 0, 4)
                if mode >= 2 and np.sort(loads)[1] < 0.03:
                    direction[loads < 0.03] = -0.7
                for mm in [0.3, 0.9, 2.0]:
                    u = ctrl + gain[ix] @ (direction * mm * 0.001)
                    val = cost(predict(u))
                    if val < score:
                        best = u
                        score = val
                    if score < 1e-6:
                        break
                touched[0] += 1
                touched[1] += int(score < start)
                ctrl = best
        e.command[e.i] = ctrl
        d.ctrl[ids] = ctrl
        return old(m, d, *extra, **kw)

    mj.mj_step = step
    try:
        r = test((seed, i, j, stroke, gap, 20, 0.35, 5, pinch, 0.11))
        r.update(
            mode_id=mode,
            amp=amp,
            damping=damping,
            stroke=stroke,
            pinch=pinch,
            alpha=alpha,
            cut=cut,
            triggers=touched[0],
            changes=touched[1],
        )
        return r
    finally:
        mj.mj_step = old


def execute(name, cases):
    with Pool(3) as pool, open("runs/" + name + ".jsonl", "x") as out:
        for x in pool.imap(trial, cases):
            out.write(json.dumps(x, default=float) + "\n")
            out.flush()


if __name__ == "__main__":
    execute(
        "pilot",
        [
            (22, i, 2, 3, 0.35, 4.5, a, d)
            for i in range(40, 44)
            for a, d in [(0, 0), (1, 0), (2, 0.15), (-1, 0.15)]
        ],
    )
