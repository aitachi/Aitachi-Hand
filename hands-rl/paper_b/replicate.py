"""Test the one shrinkage contrast on a new seed cohort."""

import sys
import neural as n
import pandas as pd
import numpy as np
from analyze import inference


def summarize():
    cohorts = []
    for s in ["confirm", "transfer"]:
        d = pd.read_csv(n.ROOT / s / "summary.csv")
        cohorts.append(
            d.query('task=="all" and contrast=="aware-fixed"').assign(stage=s)
        )
    combined = pd.concat(cohorts, ignore_index=True)
    combined["holm"] = (combined.p.sort_values() * [2, 1]).cummax().clip(upper=1)
    combined.to_csv(n.ROOT / "joint.csv", index=False)
    print(combined[["stage", "delta", "lo", "hi", "p", "holm"]])
    if not (n.ROOT / "repeat/results.csv").exists():
        return
    df = pd.read_csv(n.ROOT / "repeat/results.csv")
    ix = ["task", "algo", "seed"]
    tab = df.pivot(index=ix, columns="arm", values="final")
    assert tab.shape == (288, 5) and np.isfinite(tab).all().all()
    picked = df.merge(pd.read_csv(n.ROOT / "locked.csv"))
    for c in ["fixed", "aware"]:
        tab[c] = picked[picked.arm == picked[c]].set_index(ix).final
    data = []
    for a, b in [
        ("shrink", "adam"),
        ("shrink", "score"),
        ("shrink", "fixed"),
        ("aware", "fixed"),
        ("adam", "score"),  # post hoc diagnostic for the B19 weight forecast
    ]:
        x = tab[a] - tab[b]
        for (task, algo), v in [(("all", "all"), x.groupby("seed").mean())] + list(
            x.groupby(level=[0, 1])
        ):
            data.append(
                dict(task=task, algo=algo, contrast=a + "-" + b, **inference(v))
            )
    out = pd.DataFrame(data)
    out.to_csv(n.ROOT / "repeat/summary.csv", index=False)
    print(out[out.task == "all"][["contrast", "delta", "lo", "hi", "p", "wins"]])


if __name__ == "__main__":
    if sys.argv[1] == "train":
        n.run("repeat", 24)
    elif sys.argv[1] == "analyze":
        summarize()
    else:
        raise ValueError("Expected train or analyze")
