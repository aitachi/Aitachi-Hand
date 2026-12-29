"""Exploratory paired differences between scheduled change groups, fixed gate."""

import numpy as np

from analysis import ci, hold, model
from gate import metrics, write


def contrasts():
    d = hold()
    a = metrics(d, *model(20))
    rows = []
    for subset in ("all", "contact", "free"):
        mask = (
            np.ones_like(d["hit"], bool)
            if subset == "all"
            else d["hit"] == (subset == "contact")
        )
        for key, x in {
            "net_delta": a["diff"],
            "skip_truth": a["gain"],
            "skip_prediction": a["pred"],
            "skip_bias": a["gain"] - a["pred"],
        }.items():

            def estimate(event, subset_mask=mask, metric=key, value=x):
                chosen = np.broadcast_to(
                    (subset_mask & (d["when"] == event))[:, None, :], value.shape
                )
                if metric.startswith("skip"):
                    chosen = chosen & ~a["buy"]
                n = chosen.reshape(24, -1).sum(-1)
                assert n.min() > 0
                return (value * chosen).reshape(24, -1).sum(-1) / n

            for base in (99, 11):
                v, lo, hi = ci(estimate(18) - estimate(base))
                rows.append(
                    {
                        "group": subset,
                        "metric": key,
                        "late_minus": base,
                        "mean": v,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    write("interaction.csv", rows)


if __name__ == "__main__":
    contrasts()
