"""Simultaneous one-sided limits conditional on the locked controller population."""

import csv

import numpy as np
from scipy.stats import beta

NAMES = ["ppo", "a2c", "trpo", "sac", "td3"]
ETA = np.array([0, 0.02, 0.05, 0.10])
EPS = 0.05 / (80 * 9)


def write(name, rows):
    with open(name, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def certify(z):
    # size, harm, rescue, both, none, then sums and squared sums
    n = z[..., 0]
    assert (n > 1).all()

    def lower(k):
        return np.where(k > 0, beta.ppf(EPS, k, n - k + 1), 0)

    success = lower(z[..., 2]) + lower(n - z[..., 1]) - 1
    saved = lower(z[..., 4]) + lower(n - z[..., 3]) - 1
    m = n[..., None]
    sums = z[..., 5:10]
    means = sums / m
    var = np.maximum(0, (z[..., 10:] - sums**2 / m) / (m - 1))
    h = np.log(2 / EPS)
    r = np.sqrt(2 * var * h / m) + 7 * h * np.r_[2.02, 1 - ETA] / (3 * (m - 1))
    net = means[..., 0] - r[..., 0]
    excess = means[..., 1:] + r[..., 1:]
    # A pre-episode Bernoulli draw against the early-only reference.
    cap = np.minimum(1, ((0.15 - ETA) * 0.02 / excess).max(-1))
    allowed = (success >= 0) & (saved > 0) & (net >= 0)
    q = np.where(allowed, cap, 0).min(1, keepdims=True)
    upper = (ETA + q[..., None] * excess / 0.02).min(-1)
    assert upper.max() <= 0.15000001
    out = []
    for d, l, g in np.ndindex(n.shape):
        k = (d, l, g)
        w = q[d, 0, g]
        out.append(
            {
                "delay": 4 * d,
                "law": l,
                "method": NAMES[g // 2],
                "load": g % 2,
                "n": int(n[k]),
                "harm": int(z[k][1]),
                "rescue": int(z[k][2]),
                "both": int(z[k][3]),
                "none": int(z[k][4]),
                "success": success[k],
                "saving": saved[k],
                "gain": net[k],
                "raw_tail": (ETA + excess[k] / 0.02).min(),
                "weight": w,
                "tail": upper[k],
                "deployed_success": w * success[k],
                "deployed_saving": w * saved[k],
                "deployed_gain": w * net[k],
            }
        )
    write("limits.csv", out)
    print("active", (q > 0).sum((1, 2)), "fractional", ((q > 0) & (q < 1)).sum((1, 2)))
    return q[:, 0, :], allowed.all(1), cap.min(1)


if __name__ == "__main__":
    certify(np.load("runs/counts.npy").sum(0))
