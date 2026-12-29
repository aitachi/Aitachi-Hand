"""Secondary robust randomization across budget branches on the existing simultaneous event."""

import numpy as np
from scipy.optimize import linprog

from inference import GRID, NAMES, POL, cp, limits, write
from report import R, ci, tail


def envelopes(x):
    eps = 0.05 / (80 * 4 * 13)
    z, u = limits(x, eps)
    success = np.where(
        z["success_sign"] > 0,
        np.maximum(z["success"], 2 * z["success_sign"] * cp(x[..., 2], x[..., 0], eps)),
        z["success"],
    )
    saved = np.where(
        z["cost_sign"] > 0,
        np.maximum(z["saving"], 2 * z["cost_sign"] * cp(x[..., 4], x[..., 0], eps)),
        z["saving"],
    )
    return np.stack([success, saved, z["paired_gain"]], -1), u


def allocate(a):
    b, u = envelopes(a.sum(0))
    w = np.zeros((4, 10, 4))
    rows = []
    for d, g in np.ndindex(4, 10):
        s, c, n = np.moveaxis(b[d, :, :, g], -1, 0)
        costs = u[d, :, :, g]
        best = 0.0
        for i, j in np.ndindex(4, 4):
            A = np.vstack([-s, -c, -n, np.ones(4), costs[0, :, i], costs[1, :, j]])
            A = np.column_stack([A, [0, 0, 0, 0, 1, 1, 0, 0, 0]])
            h = np.r_[0, 0, -1e-6, -1e-6, 0, 0, 1, 0.02 * (0.15 - GRID[[i, j]])]
            p = linprog([0, 0, 0, 0, -1], 1000 * A, 1000 * h, method="highs")
            if not p.success:
                assert p.status == 2, p.message
                continue
            v = p.x[:4]
            v = v / max(v.sum(), 1.0)
            score = (n @ v).min()
            if score > best and (s @ v).min() >= -1e-12 and (c @ v).min() > 0:
                best = score
                w[d, g] = v
        v = w[d, g]
        limit = (GRID + np.einsum("lkt,k->lt", costs, v) / 0.02).min(1).max()
        assert limit <= 0.1500001
        rows.append(
            dict(
                delay=4 * d,
                method=NAMES[g // 2],
                load=g % 2,
                **dict(zip(POL, v, strict=True)),
                fallback=1 - v.sum(),
                success=(s @ v).min(),
                saving=(c @ v).min(),
                gain=best,
                upper=limit,
            )
        )
    write("allocation.csv", rows)
    return w


def assess(w):
    series = []
    for d, l in np.ndindex(4, 2):
        with np.load(R / f"paired{d}{l}.npz") as z:
            a = z["plans"].astype(int)
            p = w[d, 2 * z["method"] + z["hit"].astype(int)]
            ix = np.arange(len(p))[:, None]
            dy = z["y"][ix, a].astype(float) - z["y"][:, 2:3]
            ds = z["ok"][ix, a] - z["ok"][:, 2:3]
            save = 1 - a % 2 - a // 2
            vals = np.stack([dy + 0.01 * save, ds, save, np.ones_like(ds)], -1)
            series.append((100 * (p[:, :, None] * vals).sum(1), -dy, p, z["method"]))
    value, loss, weight, m = [np.concatenate(x) for x in zip(*series, strict=True)]
    delays = np.repeat(np.arange(4), len(m) // 4)
    rows = []
    for key, mask in [
        ("all", m >= 0),
        *[(f"d{4 * i}", delays == i) for i in range(4)],
        *[(name, m == i) for i, name in enumerate(NAMES)],
    ]:
        # Pad unused mass implicitly by rescaling the discrete tail population.
        l = loss[mask].flatten()
        p = weight[mask].flatten()
        r = {"scope": key, "cvar": 100 * tail(l, 4 * p)}
        idx = np.tile(np.repeat(np.arange(24), 360 * 512 // 24), 8)[mask]
        blocks = np.stack(
            [np.bincount(idx, v) / np.bincount(idx) for v in value[mask].T]
        )
        for name, v in zip(
            ["gain", "success", "saving", "active"], blocks, strict=True
        ):
            r[name], r[name + "_lo"], r[name + "_hi"] = ci(v)
        rows.append(r)
    write("allocation_test.csv", rows)


if __name__ == "__main__":
    assess(allocate(np.load(R / "counts.npy")))
