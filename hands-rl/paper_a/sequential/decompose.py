"""Conditional allocation identity. No access to branch outcomes before the gate."""

import numpy as np

from study import predict, read, stats, write
from validate import frozen, merge


def run(name, d, clusters, rows):
    cfg, w = frozen(20)
    v = predict(d, "", cfg, w)
    g = d["y"][..., 1].astype(float) - d["y"][..., 0]
    for c in [0.01, 0.04]:
        q = (v > c).astype(float)
        live = np.broadcast_to(np.arange(5)[None, :, None] < 4, g.shape)
        assert not np.any(q[~live])
        cov = (q - q.mean(-1, keepdims=True)) * g
        short = (1 - q) * (c - g.mean(-1, keepdims=True)) * live
        gap = (q - live.astype(float)) * (g - c)
        assert np.allclose((gap - short - cov).mean(-1), 0, atol=1e-12)
        skip = (q == 0) & live
        p = skip.mean()
        delta, lo, hi = stats(gap.reshape(-1, clusters, 5, g.shape[-1]).mean((0, 2, 3)))
        rows.append(
            {
                "panel": name,
                "cost": c,
                "skip": p,
                "skipped_value": g[skip].mean(),
                "forecast": v[skip].mean(),
                "targeting": cov.mean(),
                "volume": short.mean(),
                "gap": delta,
                "lo": lo,
                "hi": hi,
            }
        )


if __name__ == "__main__":
    raw = merge()
    rows = []
    for i in ["source", "target", 4, 5, 6]:
        m = (
            raw["task"] < 4
            if i == "source"
            else raw["task"] >= 4
            if i == "target"
            else raw["task"] == i
        )
        run(str(i), {k: x[m] for k, x in raw.items()}, 24, rows)
    for i in [0, 1]:
        run("rail" + str(i), read("rail" + str(i)), 24, rows)
    write("decomposition.csv", rows)
    for r in rows:
        print(
            r["panel"],
            r["cost"],
            *[
                round(r[k] * 100, 4)
                for k in [
                    "skip",
                    "forecast",
                    "skipped_value",
                    "targeting",
                    "volume",
                    "gap",
                ]
            ],
        )
