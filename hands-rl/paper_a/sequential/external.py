"""Frozen price response across extra training scales and external contact dynamics."""

import json

import numpy as np

from study import predict, read, stats, write
from validate import frozen


def main():
    cfg, w = frozen(20)
    rows = []
    gpu = []
    for key in ["rail0", "rail1", "wide0", "wide1", "wide3", "long0", "long1", "long3"]:
        d = read(key)
        if "info" in d:
            a = json.loads(str(d["info"]))
            gpu.append(dict(run=key, **a, rate=a["steps"] / a["seconds"]))
        p = predict(d, "", cfg, w)
        y0 = d["y"][..., 0].astype(float)
        y1 = d["y"][..., 1].astype(float)
        assert np.array_equal(y0[:, 4], y1[:, 4])
        for cost in [0.005, 0.01, 0.02, 0.04, 0.08]:
            q = (p > cost).astype(float)
            change = y1 - cost - y0
            net = y0 + q * change
            e = y0 + change * (np.arange(5)[None, :, None] < 4)
            rnd = y0 + change * q.mean(-1, keepdims=True)
            delta, lo, hi = stats((net - e).mean((1, 2)))
            rows.append(
                {
                    "panel": key,
                    "cost": cost,
                    "buy": q.mean(),
                    "net": net.mean(),
                    "expiry": e.mean(),
                    "delta": delta,
                    "lo": lo,
                    "hi": hi,
                    "matched": (net - rnd).mean(),
                    "always": (net - y1 + cost).mean(),
                    "never": (net - y0).mean(),
                }
            )
    contrast = []
    for k in [0, 1]:
        d = read("rail" + str(k))
        score = predict(d, "", cfg, w)
        gap = d["y"][..., 1] - d["y"][..., 0] - 0.01
        contrast.append(((score <= 0.01) * (-gap)).mean((1, 2)))
    diff, lo, hi = stats(contrast[1] - contrast[0])
    write("block_effect.csv", [{"delta": diff, "lo": lo, "hi": hi}])
    write("extra.csv", rows)
    write("gpu.csv", gpu)
    for x in rows:
        if x["cost"] in (0.01, 0.04):
            print(
                x["panel"],
                x["cost"],
                *[
                    round(100 * x[k], 4)
                    for k in ("delta", "lo", "hi", "matched", "never")
                ],
            )


if __name__ == "__main__":
    main()
