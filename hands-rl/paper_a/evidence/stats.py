import numpy as np, json, csv
from pathlib import Path
from scipy.stats import trim_mean

R = Path("runs")


def save(name, a):
    with open(name + ".csv", "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(a[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(a)


def stats(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(155)
    lo, hi = np.quantile(rng.choice(x, (30000, len(x))).mean(1), [0.025, 0.975])
    flips = rng.choice([-1, 1], (100000, len(x)))
    p = (1 + np.sum(abs(flips @ x) >= abs(x.sum()) - 1e-10)) / 100001
    return dict(
        n=len(x),
        mean=x.mean(),
        lo=lo,
        hi=hi,
        median=np.median(x),
        iqm=trim_mean(x, 0.25),
        wins=sum(x > 0),
        p=p,
    )


def native():
    a = []
    b = []
    for i in range(68):
        z = [
            json.load(open(f"records/{i}_{k}.json"))
            for k in ["base", "fixed", "adaptive"]
        ]
        assert (
            len(set((r["env"], r["seed"], r["algo"], r["total_steps"]) for r in z)) == 1
        )
        for r in z:
            assert len(r["trace"]) > 0
            b.append(
                dict(
                    task=r["env"],
                    algo=r["algo"],
                    seed=r["seed"],
                    arm=r["arm"],
                    steps=r["total_steps"],
                    seconds=r["wall_s"],
                    gate=np.mean(r["trace"], 0)[0],
                    ridge=np.mean(r["trace"], 0)[1],
                    success=r["eval_success"],
                    ret=r["eval_return"],
                    noise=r["eval_success_noisy"],
                )
            )
    save("native", b)
    for e, m in sorted(set((r["task"], r["algo"]) for r in b)):
        for metric in ["success", "ret", "noise"]:
            values = np.array(
                [r[metric] for r in b if r["task"] == e and r["algo"] == m]
            ).reshape(-1, 3)
            for j, k in [(2, 0), (2, 1), (1, 0)]:
                a.append(
                    dict(
                        task=e,
                        algo=m,
                        metric=metric,
                        contrast=["base", "fixed", "adaptive"][j]
                        + "-"
                        + ["base", "fixed"][k],
                        baseline=values[:, k].mean(),
                        candidate=values[:, j].mean(),
                        **stats(
                            (values[:, j] - values[:, k])
                            * (1 if metric == "ret" else 100)
                        ),
                    )
                )
    save("native_stats", a)
    print("steps", sum(r["steps"] for r in b))
    for r in a:
        if r["metric"] == "success" and (
            r["contrast"] == "adaptive-fixed"
            or r["task"] == "walker"
            and r["algo"] == "ppo"
        ):
            print(
                r["task"],
                r["algo"],
                r["contrast"],
                np.round(
                    [r[k] for k in ("mean", "lo", "hi", "median", "iqm", "wins")], 3
                ),
            )


def compact():
    a = [dict(np.load(R / f"confirm{i}.npz")) for i in range(30)]
    b = []
    raw = []
    for arm in [k[:-8] for k in a[0] if k.endswith("_metrics")]:
        x = np.array([r[arm + "_metrics"] for r in a], float).reshape(30, 3, 3, 5)
        for i in range(30):
            raw.append(
                dict(
                    seed=i,
                    arm=arm,
                    score=x[i, :, :, 0].mean() * 100,
                    success=x[i, :, :, 1].mean() * 100,
                    tail=x[i, :, :, 2].mean() * 100,
                )
            )
        if arm == "adaptive":
            ref = x
            continue
        for alg in range(-1, 3):
            v = (ref - x)[:, :, :, 0] * 100
            out = v.mean((1, 2)) if alg < 0 else v[:, alg].mean(1)
            b.append(
                dict(
                    control=arm,
                    algorithm=["ppo", "a2c", "trpo", "all"][alg],
                    **stats(out),
                    holm="",
                )
            )
    tests = sorted(
        [
            r
            for r in b
            if r["control"] in ["fixed", "matched"] and r["algorithm"] == "all"
        ],
        key=lambda r: r["p"],
    )
    tests[0]["holm"] = min(1, tests[0]["p"] * 2)
    tests[1]["holm"] = max(tests[0]["holm"], tests[1]["p"])
    save("compact", b)
    save("seeds", raw)
    for r in b:
        if r["algorithm"] == "all":
            print(
                r["control"],
                np.round(
                    [r[k] for k in ("mean", "lo", "hi", "median", "iqm", "wins", "p")],
                    5,
                ),
            )


if __name__ == "__main__":
    native()
    if len(list(R.glob("confirm*"))) == 30:
        compact()
