"""Exploratory source-task sensitivity. No target feedback is used for decisions."""

import numpy as np
from analyze import ALGS, SD, TASKS, bins, choose, evaluate, load, write

z, y = load()
rows = []
for mi, method in enumerate(ALGS):
    v, k, _ = evaluate(z, y, mi, 2, 0.01)
    ix = slice(3 + mi * 10, 13 + mi * 10)
    for t, task in enumerate(TASKS):
        means = []
        for env in range(5):
            if env == t:
                continue
            f = bins(z[env, :3, :64]).ravel()
            val = y[env, :3, :3, :64].transpose(0, 2, 1).reshape(-1, 3)
            means.append(np.array([val[f == i].mean(0) for i in range(4)]))
        Q = np.asarray(means) - [0, 0, 0.01]
        # Minimize the worst empirical regret relative to each source's own optimum.
        regret = Q.max(-1, keepdims=True) - Q
        fixed = regret.max(0).argmin(-1)[bins(z[t, ix])]
        policies = [fixed]
        for j in range(5):
            keep = [i for i in range(5) if i not in (t, j)]
            b = bins(z[keep, :3, :64]).ravel()
            u = y[keep, :3, :3, :64].transpose(0, 1, 3, 2).reshape(-1, 3)
            q = np.array([u[b == i].mean(0) for i in range(4)])
            a = choose(q, z[t, ix], 0.01)
            if j == t:
                assert np.array_equal(a, k[t])
            policies.append(a)
        for label, act in zip(["minimax"] + TASKS, policies, strict=True):
            gains = y[t, ix, :3].transpose(0, 2, 1)
            reward = np.take_along_axis(gains, act[..., None], axis=-1)[..., 0]
            net = reward - 0.01 * (act == 2) - SD
            rows.append(
                {
                    "method": method,
                    "target": task,
                    "omit": label,
                    "disagree": (act != k[t]).mean(),
                    "buy": (act == 2).mean(),
                    "net": net.mean(),
                    "vs_gate": net.mean() - v["gate"][t].mean(),
                }
            )
write("stress", rows)
