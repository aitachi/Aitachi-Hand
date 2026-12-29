"""Retrospective matched schedule randomization and two-joint transfer."""

import numpy as np

from inference import write
from report import R, ci, tail


def summary(y, s, a, weight):
    idx = np.arange(len(a))
    b = (1 - a % 2 - a // 2).astype(float)
    b[a == 3] = -1
    dx = y[idx, a].astype(float) - y[:, 2]
    ok = s[idx, a] - s[:, 2]
    vals = np.stack([dx + 0.01 * b, ok, b], axis=1)
    return vals * weight[:, None] * 100, dx


def compare():
    rows = []
    for d in range(4):
        for l in (0, 1):
            with np.load(R / f"paired{d}{l}.npz") as f:
                key = f["method"] * 2 + f["hit"]
                a = f["raw"].astype(int)
                y = f["y"].astype(float)
                ok = f["ok"]
            vals = summary(y, ok, a, np.ones(len(a)))[0]
            # Average all permutations of each block's own schedule vector.
            perm = np.empty_like(vals)
            size = len(a) // 24
            for j in range(24):
                for k in range(10):
                    ix = np.where((key == k) & (np.arange(len(key)) // size == j))[0]
                    counts = np.bincount(a[ix], minlength=4) / len(ix)
                    x = y[ix] @ counts - y[ix, 2]
                    s = ok[ix] @ counts - ok[ix, 2]
                    b = np.full(len(ix), counts[0] - counts[3])
                    perm[ix] = np.column_stack([x + 0.01 * b, s, b]) * 100
            delta = (vals - perm).reshape(24, -1, 3).mean(1)
            assert np.max(abs(delta[:, 2])) < 1e-8
            r = {"delay": 4 * d, "law": l}
            for k, v in zip(("gain", "success", "saved"), delta.T, strict=True):
                r[k], r[k + "_lo"], r[k + "_hi"] = ci(v)
            rows.append(r)
    write("matched.csv", rows)


def arm():
    rows = []
    for delay in (0, 4, 8, 12):
        with np.load(R / f"arm{delay}.npz") as f:
            assert np.array_equal(f["seed"], np.repeat(np.arange(9201, 9225), 240))
            a = f["raw"].astype(int)
            if delay == 12:
                assert not (a % 2).any() and np.array_equal(
                    f["y"][:, ::2], f["y"][:, 1::2]
                )
            vals, dx = summary(f["y"], f["ok"], a, np.ones(len(a)))
            r = {
                "delay": delay,
                "n": len(a),
                "base": 100 * f["ok"][:, 2].mean(),
                "cvar": 100 * tail(-dx, np.ones(len(a))),
            }
            for k, v in zip(
                ("gain", "success", "saved"),
                vals.reshape(24, -1, 3).mean(1).T,
                strict=True,
            ):
                r[k], r[k + "_lo"], r[k + "_hi"] = ci(v)
            rows.append(r)
    write("arm.csv", rows)


if __name__ == "__main__":
    compare()
    arm()
