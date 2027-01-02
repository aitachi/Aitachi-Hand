from lock import select
from train import TASKS, ARMS, ALG, STAGES
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def load(stage, curve=False):
    start, n = STAGES[stage]
    data = pd.concat(
        [pd.read_csv(f"{stage}/{k}{'_curve' if curve else ''}.csv") for k in TASKS]
    )
    key = ["task", "algo", "arm", "seed"] + (["updates"] if curve else [])
    assert not data.duplicated(key).any()
    assert set(data.seed) == set(range(start, start + n)) and len(data) == 72 * n * (
        8 if curve else 1
    )
    assert np.isfinite(data.select_dtypes("number")).all().all()
    assert (
        data.groupby(["task", "algo", "arm"]).size().eq(n * (8 if curve else 1)).all()
    )
    return data


def inference(delta):
    x = np.asarray(delta)
    rng = np.random.default_rng(761)
    boot = rng.choice(x, (50000, len(x))).mean(1)
    lo, l90, u90, hi = np.quantile(boot, [0.025, 0.05, 0.95, 0.975])
    flips = rng.choice([-1, 1], (100000, len(x)))
    p = (1 + (np.abs(flips @ x) >= abs(x.sum()) - 1e-12).sum()) / 100001
    return dict(
        delta=x.mean(),
        lo=lo,
        hi=hi,
        l90=l90,
        u90=u90,
        within_band=l90 > -0.001 and u90 < 0.001,
        p=p,
        wins=(x > 0).sum(),
        sd=x.std(ddof=1),
    )


def locked():
    L = pd.read_csv("locked.csv")
    pd.testing.assert_frame_equal(L, select())
    return L


def main(stage):
    root = Path(stage)
    df = load(stage)
    curve = load(stage, True)
    assert curve.query("algo=='trpo'").kl.max() <= 0.01001
    keys = ["task", "algo", "arm", "seed"]
    full = df.merge(curve.groupby(keys, as_index=False).mean(), on=keys).drop(
        columns="updates"
    )
    full.groupby(keys[:3]).mean().drop(columns="seed").to_csv(root / "ablation.csv")
    data = full.merge(locked(), on=["task", "algo"])
    a = data[data.arm == data.dynamic].set_index(["task", "algo", "seed"]).sort_index()
    b = data[data.arm == data.fixed].set_index(["task", "algo", "seed"]).sort_index()
    diff = (
        a[["final", "tail", "train", "mse", "variance", "kl"]]
        - b[["final", "tail", "train", "mse", "variance", "kl"]]
    )
    diff.to_csv(root / "differences.csv")
    rows = []
    for (k, g), d in diff.groupby(level=[0, 1]):
        rows.append(
            dict(
                task=k,
                algo=g,
                fixed_mean=b.loc[(k, g), "final"].mean(),
                dynamic_mean=a.loc[(k, g), "final"].mean(),
                **inference(d.final),
                tail=d["tail"].mean(),
                train=d.train.mean(),
            )
        )
    table = pd.DataFrame(rows).sort_values("p")
    table["holm"] = (table.p * np.arange(9, 0, -1)).cummax().clip(upper=1)
    overall = diff.groupby("seed").mean()
    table.loc[len(table)] = dict(
        task="all",
        algo="all",
        fixed_mean=b.final.mean(),
        dynamic_mean=a.final.mean(),
        **inference(overall.final),
        tail=overall["tail"].mean(),
        train=overall.train.mean(),
    )
    table.to_csv(root / "summary.csv", index=False)
    print(
        table[
            ["task", "algo", "delta", "lo", "hi", "p", "wins", "holm", "within_band"]
        ].to_string(index=False)
    )
    print(full.groupby("arm")[["final", "mse", "variance", "gate"]].mean().round(6))


if __name__ == "__main__":
    main(sys.argv[1])
