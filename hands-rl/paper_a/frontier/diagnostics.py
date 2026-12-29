"""Multiplicity sensitivity within the five-family, eight-action transfer comparison."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import t

from inference import NAMES, write
from report import ci


def read(name):
    return list(csv.DictReader(Path(name).read_text().splitlines()))


def transfer():
    blocks = {(r["scope"], r["model"], r["seed"]): r for r in read("blocks.csv")}
    rows = []
    for family in NAMES:
        for model in ("suppress", "single"):
            for metric in ("gain", "success", "saved"):
                z = []
                for seed in range(9201, 9225):

                    def value(k, seed=seed, metric=metric, family=family):
                        return float(blocks[family + "_8", k, str(seed)][metric])

                    z.append(value(model) - value("flex"))
                mean, lo, hi = ci(np.array(z))
                se = np.std(z, ddof=1) / np.sqrt(24)
                p = 2 * t.sf(abs(mean / se), 23) if se > 0 else float(mean == 0)
                rows.append(
                    {
                        "method": family,
                        "model": model,
                        "metric": metric,
                        "delta": mean,
                        "lo": lo,
                        "hi": hi,
                        "p": p,
                    }
                )
    last = 0.0
    for i, r in enumerate(sorted(rows, key=lambda row: row["p"])):
        last = max(last, min(1.0, (len(rows) - i) * r["p"]))
        r["holm"] = last
    write("transfer.csv", rows)


def compare():
    a = read("decisions.csv")
    x = read("limits.csv")
    rows = []
    for n in (32, 64):
        for method in ("old", "fixed", "marginal", "sign", "binary", "joint"):
            r = [v for v in a if int(v["batches"]) == n and method == v["screen"]]
            assert len(r) == 40
            q = np.array([float(v["q"]) for v in r]).reshape(4, 10)
            rows.append(
                dict(
                    n=n,
                    screen=method,
                    total=(q > 0).sum(),
                    partial=((q > 0) & (q < 1)).sum(),
                    **{f"d{d * 4}": (q[d] > 0).sum() for d in range(4)},
                )
            )
    write("screens.csv", rows)
    out = []
    for family in NAMES:
        for plan in ("flex", "suppress", "single", "defer"):
            a = [
                v
                for v in x
                if v["method"] == family and v["plan"] == plan and v["delay"] == "8"
            ]

            def test(v):
                return (
                    (float(v["success"]) >= 0 or float(v["success_sign"]) > 0)
                    and (float(v["saving"]) > 0 or float(v["cost_sign"]) > 0)
                    and float(v["paired_gain"]) > 0
                )

            for g in ("0", "1"):
                r = [v for v in a if v["load"] == g]
                assert len(r) == 2
                out.append(
                    {
                        "method": family,
                        "plan": plan,
                        "load": g,
                        "eligible": all(map(test, r)),
                        "q": min(float(v["cap"]) for v in r)
                        if all(map(test, r))
                        else 0,
                    }
                )
    write("eligibility.csv", out)


if __name__ == "__main__":
    compare()
    transfer()
