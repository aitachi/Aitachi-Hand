"""From hands-rl, with pose plans 26_0 and 26_14 present."""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import cg_core
from cg import Engine
from cg_refine import OUT
from nx_control import shaped


def block(key):
    shape, scale, i = key
    shaped.cache_clear()
    e = Engine(26, 14) if shape == "round" else shaped(26, shape)
    import mujoco as mj

    lid = e.m.body("lid")
    assert np.isclose(lid.mass[0], 0.0022, rtol=0, atol=1e-12)
    lid.mass[0] *= scale
    lid.inertia[:] *= scale
    mj.mj_setConst(e.m, mj.MjData(e.m))
    assert np.isclose(lid.mass[0], 0.0022 * scale, rtol=0, atol=1e-12)
    b = cg_core.Bank()
    b.pool[26] = e
    cg_core.FRICTION = [
        (mu, r / 1000) for mu in (1.08, 1.2) for r in (2.35, 2.55, 2.75, 3.05)
    ]
    rows = []
    for s in range(11, 111, 11):
        pi = cg_core.actor(OUT / f"joint_{s}.npz")
        for j, (mu, r) in enumerate(cg_core.FRICTION):
            for pose in (14, 0):
                e.pose = -1
                t = 0

                def act(o, pi=pi):
                    nonlocal t
                    x = o.copy()
                    x[11:13] = [1.0, float(t < 10)]
                    u = pi(x).astype(float)
                    u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * np.float32(t < 10)
                    t += 1
                    return u

                out = b.run((26, j, 145900000 + i), pose, act)
                rows.append(
                    [
                        s,
                        mu,
                        r,
                        pose,
                        int(out["ok"]),
                        int(out["steps"]),
                        float(out["peak"]),
                        int(out["min_pairs"]),
                        float(out["spin"]),
                    ]
                )
    print(key, flush=True)
    return [key, rows]


if __name__ == "__main__":
    keys = [
        (shape, scale, i)
        for i in range(3)
        for shape in ("round", "mild", "hex")
        for scale in (0.8, 1.2)
    ]
    with Pool(10, maxtasksperchild=1) as pool:
        rows = pool.map(block, keys, chunksize=1)
    Path("hand145b.json").write_text(json.dumps(rows, allow_nan=False))
