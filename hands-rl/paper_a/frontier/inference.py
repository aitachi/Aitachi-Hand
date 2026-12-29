"""Finite-menu simultaneous inference for conditional order allocation."""

import csv

import numpy as np
from scipy.stats import beta

NAMES = ["ppo", "a2c", "trpo", "sac", "td3"]
POL = ["flex", "suppress", "single", "defer"]
GRID = np.array([0, 0.02, 0.05, 0.1])


def write(p, rows):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cp(k, n, eps):
    return np.where(k > 0, beta.ppf(eps, k, n + 1 - k), 0.0)


def radius(n, s, s2, width, eps):
    n = np.maximum(n, 2)
    h = np.log(2 / eps)
    v = np.maximum(0, (s2 - s * s / n) / (n - 1))
    return np.sqrt(2 * h * v / n) + 7 * width * h / (3 * (n - 1))


def limits(data, eps):
    # axes delay, law, plan, family/load, statistic
    n, h, r, b, z, m = np.moveaxis(data[..., :6], -1, 0)
    assert (n > 1).all() and (m <= n).all() and (r + h <= m).all()
    oldS = cp(r, n, eps) + cp(n - h, n, eps) - 1
    oldB = cp(z, n, eps) + cp(n - b, n, eps) - 1
    signS = cp(r, h + r, eps) - 0.5
    signB = cp(z, z + b, eps) - 0.5
    sums = data[..., 6:11]
    squares = data[..., 11:]
    a = n[..., None]
    err = radius(a, sums, squares, np.r_[2.02, 1 - GRID], eps)
    net = sums[..., 0] / n - err[..., 0]
    u = sums[..., 1:] / a + err[..., 1:]
    conditional = sums[..., 0] / np.maximum(m, 1) - radius(
        m, sums[..., 0], squares[..., 0], 2.02, eps
    )
    better = np.where(
        (m > 1) & (conditional >= 0), np.maximum(net, cp(m, n, eps) * conditional), net
    )
    scale = np.minimum(1, ((0.15 - GRID) * 0.02 / u).max(-1))
    return {
        "success": oldS,
        "saving": oldB,
        "success_sign": signS,
        "cost_sign": signB,
        "gain": net,
        "paired_gain": better,
        "cap": scale,
    }, u


def select(stats, kind):
    eps = 0.05 / (80 * (9 if kind == "old" else 4 * 13))
    z, u = limits(stats, eps)
    mean = (z["success"] >= 0) & (z["saving"] > 0)
    if kind not in ("old", "marginal"):
        mean = ((z["success"] >= 0) | (z["success_sign"] > 0)) & (
            (z["saving"] > 0) | (z["cost_sign"] > 0)
        )
    net = z["gain"] if kind in ("old", "marginal", "sign") else z["paired_gain"]
    q = np.where(mean & (net >= 0), z["cap"], 0).min(1)
    if kind in ("old", "fixed"):
        q[:2, 1:] = 0
        q[2:, :2] = 0
        q[2:, 3] = 0
    if kind == "binary":
        q = (q >= 1).astype(float)
    score = q * net.min(1)
    choice = np.argmax(score, 1)
    active = score.max(1) > 0
    weight = np.take_along_axis(q, choice[:, None], axis=1)[:, 0] * active
    return choice, weight, z, u


def certify(a):
    configs = {}
    counts = []
    for n in [len(a) // 2, len(a)]:
        x = a[:n].sum(0)
        for kind in ("old", "fixed", "marginal", "sign", "binary", "joint"):
            p, q, z, u = select(x, kind)
            for d, g in np.ndindex(p.shape):
                k = p[d, g]
                bound = (GRID + q[d, g] * u[d, :, k, g] / 0.02).min(1).max()
                assert bound <= 0.15000001
                counts.append(
                    {
                        "batches": n,
                        "screen": kind,
                        "delay": 4 * d,
                        "method": NAMES[g // 2],
                        "load": g % 2,
                        "plan": POL[k] if q[d, g] else "reference",
                        "q": q[d, g],
                        "tail": bound,
                    }
                )
            if n == len(a):
                configs[kind] = (p, q)
    write("decisions.csv", counts)
    rows = []
    for d, l, k, g in np.ndindex(z["gain"].shape):
        ix = (d, l, k, g)
        rows.append(
            dict(
                delay=d * 4,
                law=l,
                plan=POL[k],
                method=NAMES[g // 2],
                load=g % 2,
                **dict(
                    zip(
                        ["n", "harm", "rescue", "both", "skip", "changed"],
                        x[ix][:6].astype(int),
                        strict=True,
                    )
                ),
                **{key: v[ix] for key, v in z.items()},
            )
        )
    write("limits.csv", rows)
    print({k: int((v[1] > 0).sum()) for k, v in configs.items()})
    return configs


if __name__ == "__main__":
    certify(np.load("runs/counts.npy"))
