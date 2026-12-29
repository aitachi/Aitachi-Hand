"""Same-start comparison and sensitivity to zero observed losses."""

import json

import numpy as np

from decision import OLD, R, decide, labels, read, write
from report import ci, locked, masks, transfer


def compare(d, panel):
    from gate import forecast

    _, c, t = locked()
    skip, m, u, _ = decide(d, c, t)
    old = forecast(
        d, json.loads((OLD / "config20.json").read_text()), np.load(OLD / "gate20.npy")
    )
    prev = old <= 0.01
    g, b = labels(d)
    out = []
    for k, mask in masks(d):
        if mask.ndim == 1:
            mask = mask[:, None]
        mask = np.broadcast_to(mask[:, None, :], skip.shape)

        def byseed(x):
            return x.reshape(24, -1).sum(1)

        n = byseed(mask)
        if n.min() == 0:
            continue
        r = {"panel": panel, "group": k}
        for a, name in [(prev, "prev"), (skip, "now")]:
            s = a & mask
            r[name + "_net"] = ((0.01 - g) * s).sum() / mask.sum()
            r[name + "_succ"] = (-b * s).sum() / mask.sum()
            r[name + "_skip"] = s.sum() / mask.sum()
            r[name + "_bias"] = (
                (g - (old if name == "prev" else m))[s].mean() if s.any() else ""
            )
        for key, v in [("bias", g - m), ("excess", g - u), ("old_bias", g - old)]:
            s = mask & skip
            r[key], r[key + "_lo"], r[key + "_hi"] = (
                ci(byseed(np.where(s, v, 0.0)) / byseed(s))
                if byseed(s).min() > 0
                else ("", "", "")
            )
        out.append(r)
    return out


if __name__ == "__main__":
    write(
        "contrast.csv",
        compare(transfer(), "servo") + compare(read(R / "arm.npz"), "arm"),
    )
