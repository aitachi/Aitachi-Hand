"""Aggregate by paired seed before resampling. Recheck the B5 selections."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from analyze import inference
from run import KEY, FORKS, IDS, HORIZONS


def main():
    branch = pd.read_csv(ROOT / "branches.csv")
    assert len(branch) == len(IDS) * len(FORKS) * len(HORIZONS) * 8 * 9
    assert not branch.duplicated(KEY + ["horizon"]).any()
    assert set(branch.seed) == set(IDS) and set(branch.horizon) == set(HORIZONS)
    old = pd.read_csv(ROOT.parent / "fork.csv")
    old = old[old["update"].isin(FORKS)].set_index(KEY)
    new = branch.query("horizon==1").set_index(KEY)
    np.testing.assert_array_equal(
        old.evaluation.to_numpy(np.float32),
        new.loc[old.index].evaluation.to_numpy(np.float32),
    )
    K = KEY[:-1]
    # Use archived B5 choices, excluding the in-sample hindsight winner.
    picks = pd.read_csv(ROOT.parent / "choices.csv")
    picks = picks[picks["update"].isin(FORKS) & (picks.rule != "hindsight")].copy()
    picks = picks[K + ["rule", "choice"]].rename(columns={"choice": "arm"})
    assert not picks.duplicated(K + ["rule"]).any()
    split = picks.query("rule=='split_return'").set_index(K)
    chosen = (
        old.reset_index().loc[lambda x: x.groupby(K).selection.idxmax()].set_index(K)
    )
    assert (split.arm == chosen.loc[split.index].arm).all()
    r = branch.merge(picks, on=KEY)
    assert len(r) == len(picks) * len(HORIZONS)
    group = K + ["horizon"]
    df = r.pivot(index=group, columns="rule", values="evaluation")
    diff = df.sub(df.locked_fixed, axis=0).drop(columns="locked_fixed")
    assert np.isfinite(diff.to_numpy()).all()
    diff.to_csv(ROOT / "paired.csv")
    rows = []
    for name in diff.columns:
        agg = diff[name].groupby(["seed", "horizon"]).mean().unstack()
        for h in HORIZONS:
            rows.append(dict(rule=name, contrast=str(h), **inference(agg[h])))
        rows.append(dict(rule=name, contrast="16-1", **inference(agg[16] - agg[1])))
    table = pd.DataFrame(rows).drop(columns=["within_band", "l90", "u90"])
    key = table[(table.rule == "split_return") & table.contrast.isin(["16", "16-1"])]
    p = key.p.sort_values()
    table["holm"] = (p * [2, 1]).cummax().clip(upper=1)
    table.to_csv(ROOT / "summary.csv", index=False)
    print(table.query("rule=='split_return'").to_string(index=False))
    print(table[table.contrast.isin(["1", "16"])].to_string(index=False))
    views = []
    for col in ["task", "algo", "update"]:
        view = diff.split_return.groupby([col, "horizon"]).mean().unstack()
        print(view)
        view.index.name = "cell"
        views.append(view.assign(factor=col))
    pd.concat(views).to_csv(ROOT / "subgroups.csv")


if __name__ == "__main__":
    main()
