"""Learn rolling parameter from the physical prefix. No assigned context in the regressor."""

from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_core import actor
from cg_refine import OUT, choose
from hx_sense import make

MATERIALS = tuple(
    (1.2, r / 1000000) for r in (2000, 2400, 2800, 3200, 2050, 2450, 2950, 3050)
)


def trial(key, model):
    seed, d, k, i, j = key
    cg_core.FRICTION = MATERIALS
    pi = actor(OUT / f"joint_{seed}.npz")
    bank = make(d, k)
    case = (d, j, 106000000 + d * 100 + i)

    def simulate(mode):
        prefix = []
        estimate = []

        def control(obs):
            t = len(prefix)
            x = obs.copy()
            prefix.append(x[:10].astype(float).tolist())
            v = 3.0
            if t == 4 and model is not None:
                mean, std, beta = model
                feature = (np.ravel(prefix[:4]) - mean) / std
                estimate.append(float(np.clip(np.r_[1.0, feature] @ beta, 2.0, 3.2)))
            if t >= 10:
                v = 2.0
            elif t >= 4 and mode == "read":
                v = MATERIALS[j][1] * 1000
            elif t >= 4 and mode == "infer":
                v = estimate[0]
            x[11:13] = [1.0, v - 2]
            u = pi(x).astype(float)
            u[2] = 0.3 * u[2] + (-0.8 * x[2] + 0.43 * x[12])
            return u

        z = bank.run(case, choose(d, 0), control)
        return [prefix[:4], estimate, int(z["ok"]), len(prefix)]

    a = simulate("hold")
    if model is None:
        return [key, a]
    b, c = simulate("read"), simulate("infer")
    assert a[:2] == b[:2] == c[:2]
    return [key, a, b[2:], c[2:]]


if __name__ == "__main__":
    cal = [
        (s, 28, k, i, j)
        for s in (11, 22, 33)
        for k in ("round", "mild")
        for i in range(40, 44)
        for j in range(4)
    ]
    test = [
        (s, d, k, i, j)
        for s in (44, 55, 66)
        for d in (26, 28, 30)
        for k in ("round", "mild")
        for i in range(50, 53)
        for j in range(4, 8)
    ]
    with Pool(16) as pool:
        rows = pool.starmap(trial, [(key, None) for key in cal], chunksize=1)
        live = [
            (np.ravel(v[0]), MATERIALS[key[-1]][1] * 1000)
            for key, v in rows
            if v[-1] > 4
        ]
        X, y = map(np.array, zip(*live))
        mean, std = X.mean(0), np.maximum(1e-5, X.std(0))
        A = np.column_stack((np.ones(len(X)), (X - mean) / std))
        beta = np.linalg.solve(A.T @ A + np.diag([0.0] + [10.0] * 40), A.T @ y)
        results = pool.starmap(
            trial, [(key, (mean, std, beta)) for key in test], chunksize=1
        )
    write(
        OUT / "identify.json", [rows, [v.tolist() for v in (mean, std, beta)], results]
    )
