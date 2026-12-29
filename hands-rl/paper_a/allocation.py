"""Decompose allocation gains into purchase variation and targeting separation."""

import numpy as np
from analyze import TASKS, D, choose, evaluate, fit, load, write

z, y = load()
rows = []
for panel in (1, 2):
    if panel == 2:
        with np.load(D / "replication.npz") as f:
            z[:, 3:13] = f["z"].reshape(5, 10, 128)
            y[:, 3:13] = f["y"].reshape(5, 10, 13, 128)
    v, k, u = evaluate(z, y, 0, 2, 0.01)
    for t, name in enumerate(TASKS):
        table = fit(z, y, t, 2)[0]
        fallback = choose(table, z[t, 3:13], 0.01, (0, 1))
        Y = y[t, 3:13, :3].transpose(0, 2, 1)
        delta = Y[..., 2] - np.take_along_axis(Y, fallback[..., None], axis=2)[..., 0]
        req = k[t] == 2
        for j in range(10):
            m = req[j]
            p = m.mean()
            cov = ((m - p) * delta[j]).mean()
            sep = delta[j, m].mean() - delta[j, ~m].mean() if 0 < p < 1 else None
            assert np.isclose(cov, (v["gate"][t, j] - v["matched"][t, j]).mean())
            assert np.isclose(cov, p * (1 - p) * (sep or 0.0))
            rows.append(
                {
                    "panel": panel,
                    "task": name,
                    "seed": 3001 + panel * 100 + j,
                    "rate": p,
                    "separation": sep,
                    "gain": cov,
                }
            )
        print(
            panel,
            name,
            round(req.mean(), 4),
            round(np.mean([r["gain"] for r in rows[-10:]]) * 100, 3),
        )
write("allocation", rows)
