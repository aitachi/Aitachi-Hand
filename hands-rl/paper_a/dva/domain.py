import torch as t, numpy as np, json, sys, time
from pathlib import Path
from phaseworld import simulate

t.set_default_device("cuda")
t.backends.cuda.matmul.allow_tf32 = False
M = t.tensor(np.load("motors.npy"))


# repeated controllers, not training seeds
def data(seed, tasks, n, test=False):
    ids = t.tensor(tasks).repeat(3)
    lib = (
        ids,
        t.arange(3).repeat_interleave(len(tasks)),
        M.reshape(3, 3, 4)[:, [i % 3 for i in tasks]].reshape(-1, 4),
    )
    rows = []
    for j, d in enumerate([0, 4, 8, 12]):
        z = simulate(
            lib,
            n,
            seed + j,
            0.24 if test else 0.14,
            d,
            False,
            1.22 if test else 1.0,
            2 if test else 1.0,
            0.004 if test else 0.0,
            0.75 if test else 1.0,
        )
        # four schedules: skip, late, early, both
        y, s = z["y"][:, 1::2], z["ok"][:, 1::2]
        x = z["f0"]
        h = z["f1"].transpose(0, 1)
        rows.append(
            (
                x,
                h,
                y,
                s,
                t.full_like(x[:, 0], d / 12),
                z["task"],
                z["event"],
                z["forecast"],
            )
        )
    return tuple(map(t.cat, zip(*rows)))


def features(x, d, degree):
    fs = [x, x * x] if degree else [x]
    if degree == 2:
        fs.append((x * x.abs()).clip(-4, 4))
    if degree == 3:
        fs.append(x * x.roll(1, -1))
    a = t.cat(fs + [t.ones_like(x[..., :1])], -1)
    return t.cat(
        [a * (d == i / 3).float().reshape(-1, *([1] * (a.ndim - 1))) for i in range(4)],
        -1,
    )


def fit(x, y, r):
    return t.linalg.solve(x.T @ x + t.eye(x.size(1)) * r, x.T @ y)


def forecast(tr, batches):
    def basis(b):
        a = t.cat([b[0], b[7][:, :1]], 1)
        return t.cat([a, a * a, t.ones_like(a[:, :1])], 1)

    coef = fit(basis(tr), tr[7][:, 1:], 10)

    def apply(b):
        hazard, survive = (basis(b) @ coef).clip(0, 1).unbind(1)
        f = t.stack([hazard, survive, hazard * (1 - survive)], 1)
        x, h, *rest = b
        return (t.cat([x, f], 1), t.cat([h, f[:, None, :].expand(-1, 2, -1)], 2), *rest)

    return tuple(map(apply, batches))
