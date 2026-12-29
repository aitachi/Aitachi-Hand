"""Exact multinomial success-screen power, with bounded omitted mass from discordance tails."""

import numpy as np
from scipy.stats import beta, binom

from inference import write


def minimum(n, m, eps):
    # Smallest rescue count for which the two marginal CP bounds cross.
    k = np.arange(m.max() + 1)
    lower = np.zeros(len(k))
    lower[1:] = beta.ppf(eps, k[1:], n - k[1:] + 1)
    upper = beta.isf(eps, k + 1, n - k)
    left = np.zeros_like(m)
    right = m + 1
    while np.any(left < right):
        mid = (left + right) // 2
        hit = (mid <= m) & (
            lower[mid.clip(0, m.max())] >= upper[np.maximum(m - mid, 0)]
        )
        left = np.where(hit, left, mid + 1)
        right = np.where(hit, mid, right)
    return left


def calculate():
    rows = []
    for n in (50000, 200000, 500000):
        for rho in (0.0001, 0.001, 0.01):
            m = np.arange(int(binom.isf(1e-13, n, rho)) + 1)
            mass = binom.pmf(m, n, rho)
            assert 1 - mass.sum() < 1e-11
            old = minimum(n, m, 0.05 / 720)
            matched = minimum(n, m, 0.05 / 4160)
            sign = binom.isf(0.05 / 4160, m, 0.5).astype(int) + 1
            joint = np.minimum(sign, matched)
            for p in (0.5, 0.55, 0.6, 0.7, 0.9):
                r = {"n": n, "discordance": rho, "rescue_share": p}
                for name, cut in [
                    ("legacy", old),
                    ("matched", matched),
                    ("paired", sign),
                    ("joint", joint),
                ]:
                    r[name] = float(mass @ binom.sf(cut - 1, m, p))
                if p == 0.5:
                    assert r["joint"] <= 3 * 0.05 / 4160 + 1e-11
                rows.append(r)
    write("power.csv", rows)


if __name__ == "__main__":
    calculate()
