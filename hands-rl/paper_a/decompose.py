"""Retrospective decomposition. Target cell optima are optimistic, never deployed."""

import numpy as np
from analyze import TASKS, bins, choose, fit, load, write

z, y = load()
rows = []
for price in (0, 0.005, 0.01, 0.02, 0.05):
    stats = []
    for t, name in enumerate(TASKS):
        q = fit(z, y, t, 2)[0] - [0, 0, price]
        b = bins(z[t, 3:13]).ravel()
        target = y[t, 3:13, :3].transpose(0, 2, 1).reshape(-1, 3) - [0, 0, price]
        Q = np.stack([target[b == i].mean(0) for i in range(4)])
        w = np.bincount(b) / b.size
        delta = Q - q
        bound = np.ptp(delta, axis=1)
        idx = choose(q + [0, 0, price], np.array([-0.2, -0.05, 0.05, 0.2]), price)
        gap = np.sort(q)[:, -1] - np.sort(q)[:, -2]
        regret = Q.max(1) - Q[np.arange(4), idx]
        assert np.all(regret <= bound + 1e-12) and not np.any(
            (gap > bound + 1e-12) & (regret > 1e-12)
        )
        net = w @ Q[np.arange(4), idx] - 0.002
        stats.append(
            [
                *(w @ Q),
                w @ Q.max(1),
                w @ regret,
                w @ bound,
                w @ (gap > bound + 1e-12),
                net,
            ]
        )
    for t, label in enumerate(TASKS + ["macro"]):
        row = stats[t] if t < 5 else np.mean(stats, 0)
        base = max(row[:3])
        oracle, regret, bound, share, net = row[3:]
        J = oracle - base
        assert abs(net - base - (J - regret - 0.002)) < 1e-12
        rows.append(
            {
                "price": price,
                "task": label,
                "best_constant": base,
                "oracle": oracle,
                "J": J,
                "L": regret,
                "h": 0.002,
                "D": bound,
                "stable_share": share,
                "net_delta": net - base,
            }
        )
write("decomposition", rows)
