"""ORCA command projection using a one-step simulation clone. Real state only evolves via mj_step."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "triage"))
from profile_hand import Pool, json, make, matrix, mj, np, test


def trial(args):
    seed, i, j, mode, alpha, cut, *control = args
    stroke, pinch, gap = control or (0, 1.0, 0.35)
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
            (22, i, 2, *k)
            for k in [(0, 1, 0), (1, 1, 5), (1, 0.5, 5), (2, 0.5, 5), (2, 0.25, 4)]
            for i in range(20, 26)
        ],
    )
