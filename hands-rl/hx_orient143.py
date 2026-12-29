"""Explicit pose reload and exact pre-contact state matching across collision models."""

import hashlib
from multiprocessing import Pool

import numpy as np

import cg_core
from cg import Engine, write
from cg_core import actor
from cg_refine import OUT
from nx_control import make_profile

MATS = tuple((mu, r / 1000) for mu in (1.16, 1.2, 1.22) for r in (2.3, 2.4, 2.5, 3.1))


def trial(key):
    n, phase, i = key
    cg_core.FRICTION = MATS
    bank = cg_core.Bank()
    if n:
        theta = (np.arange(n) + phase) * 2 * np.pi / n
        e = make_profile(26, np.c_[np.cos(theta), np.sin(theta)])
    else:
        e = Engine(26, 14)
    bank.pool[26] = e
    old = e.advance

    def trace(pre, *args, **kwargs):
        if not e.i:
            arrays = [
                e.d.qpos,
                e.d.qvel,
                e.error,
                pre,
                e.m.body("stage").pos,
                e.m.body("lid").inertia,
            ]
            arrays.extend(
                getattr(e, k) for k in ("pre", "shifts", "loop", "rise", "arc", "local")
            )
            marks.append(
                hashlib.sha256(
                    b"".join(np.asarray(a).tobytes() for a in arrays)
                ).hexdigest()
            )
        return old(pre, *args, **kwargs)

    e.advance = trace
    rows = []
    for seed in (33, 55):
        pi = actor(OUT / f"joint_{seed}.npz")
        for j in range(len(MATS)):
            for pose in (14, 0):
                e.pose = -1
                marks = []
                t = 0

                def control(obs, pi=pi):
                    nonlocal t
                    x = obs.copy()
                    x[11:13] = [1.0, float(t < 10)]
                    u = pi(x).astype(float)
                    u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * np.float32(t < 10)
                    t += 1
                    return u

                z = bank.run((26, j, 146000000 + i), pose, control)
                assert len(marks) == 1
                rows.append(
                    [
                        seed,
                        j,
                        pose,
                        marks[0],
                        int(z["ok"]),
                        z["steps"],
                        z["spin"],
                        z["peak"],
                        z["min_pairs"],
                    ]
                )
    return key, rows


if __name__ == "__main__":
    keys = [
        (n, p, i)
        for n in (0, 32, 64, 128)
        for p in ((0, 0.5) if n else (0,))
        for i in range(6)
    ]
    with Pool(10, maxtasksperchild=2) as pool:
        write(OUT / "orient143.json", pool.map(trial, keys, chunksize=1))
