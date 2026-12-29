"""Transfer the untouched A147 weights onto identical A148 histories and branches."""

import json
import sys
from pathlib import Path

import numpy as np

from analysis import byseed, ci, hold, model
from gate import METHODS, metrics, read, write

OLD = Path(__file__).resolve().parent.parent / "sequential"
sys.path.insert(0, str(OLD))
from study import predict


def previous(d):
    cfg = json.loads((OLD / "runs/cfg20.json").read_text())
    w = np.load(OLD / "runs/w20.npy")
    history = d["history"].astype(float)
    obs = history[..., [2, 0, 1]]
    obs -= obs.mean(-2, keepdims=True)
    gram = obs.swapaxes(-1, -2) @ obs
    rhs = obs.swapaxes(-1, -2) @ history[..., 3, None]
    beta = np.linalg.solve(gram + 0.003 * np.eye(3), rhs)[..., 0]
    x, v = d["state"][..., 2], d["state"][..., 3]
    basis = np.stack([x, v, x * abs(x), v * abs(v)], -1)
    control = np.tanh((basis * d["w"][:, None, :]).sum(-1))
    feat = np.concatenate([d["state"], control[..., None], beta], axis=-1)
    return predict({"x": feat, "w": d["w"]}, "", cfg, w)[:, :4]


def comparison():
    rows = []
    for panel, d in [
        ("test", hold()),
        ("rail0", read("rail0")),
        ("rail1", read("rail1")),
    ]:
        a = metrics(d, *model(20))
        old = previous(d)
        oldbuy = old > 0.01
        oldnet = a["never"] + oldbuy * (a["gain"] - 0.01)
        for i, key in enumerate(["all", *METHODS]):
            m = (d["method"] == i - 1) if i else d["method"] >= 0
            delta, lo, hi = ci(byseed((a["net"] - oldnet)[m]))
            e = a["gain"][m]
            mask = ~a["buy"][m]
            rows.append(
                {
                    "panel": panel,
                    "method": key,
                    "prior": oldnet[m].mean(),
                    "current": a["net"][m].mean(),
                    "delta": delta,
                    "lo": lo,
                    "hi": hi,
                    "prior_buy": oldbuy[m].mean(),
                    "current_buy": a["buy"][m].mean(),
                    "prior_mse": ((old[m].clip(-1, 1) - e) ** 2).mean(),
                    "current_mse": ((a["pred"][m] - e) ** 2).mean(),
                    "old_on_current_skips": old[m][mask].clip(-1, 1).mean(),
                    "new_on_current_skips": a["pred"][m][mask].mean(),
                    "actual": e[mask].mean(),
                }
            )
    write("historical.csv", rows)
    for r in rows:
        if r["panel"] == "test" or r["method"] == "all":
            print(
                r["panel"],
                r["method"],
                *[
                    round(r[k] * 100, 4)
                    for k in [
                        "prior",
                        "current",
                        "delta",
                        "lo",
                        "hi",
                        "prior_mse",
                        "current_mse",
                        "old_on_current_skips",
                        "new_on_current_skips",
                        "actual",
                    ]
                ],
            )


if __name__ == "__main__":
    comparison()
