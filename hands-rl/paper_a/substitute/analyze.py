import numpy as np, csv, json
from scipy.stats import t
from pathlib import Path

R = Path("runs")


def write(fn, a):
    with open(fn + ".csv", "w", newline="") as f:
        b = csv.DictWriter(f, fieldnames=list(a[0]), lineterminator="\n")
        b.writeheader()
        b.writerows(a)


def ci(x):
    x = np.asarray(x, dtype=float)
    h = x.std(ddof=1) * t.ppf(0.975, len(x) - 1) / np.sqrt(len(x))
    return dict(
        n=len(x),
        mean=x.mean(),
        lo=x.mean() - h,
        hi=x.mean() + h,
        wins=int((x > 0).sum()),
    )


def test(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(178)
    flips = rng.choice([-1, 1], (100000, len(x)))
    return (1 + np.sum(abs(flips @ x) >= abs(x.sum()) - 1e-12)) / 100001


def motor():
    a = [dict(np.load(R / f"confirm{i}.npz")) for i in range(24)]
    arms = [k[:-8] for k in a[0] if k.endswith("_metrics")]
    rows = []
    summary = []
    curves = []
    for arm in arms:
        v = (
            np.stack([z[arm + "_metrics"] for z in a])
            .astype(float)
            .reshape(24, 3, 3, 5)
        )
        h = np.stack([z[arm + "_h"] for z in a]).astype(float).reshape(24, 3, 3, 96)
        for i, j, k in np.ndindex(24, 3, 3):
            rows.append(
                dict(
                    seed=i,
                    method=names[j],
                    task=k + 6,
                    arm=arm,
                    **dict(zip(keys, v[i, j, k])),
                    s_per_seed=float(a[i][arm + "_seconds"]),
                )
            )
        for it in range(96):
            curves.append(
                dict(
                    arm=arm,
                    update=it + 1,
                    steps=(it + 1) * 4096,
                    reward=h[:, :, :, it].mean(),
                    prefix=h[:, :, :, : it + 1].mean(),
                )
            )
        if arm == "adaptive":
            ref = v
            continue
        for j in range(-1, 3):
            for k, key in enumerate(keys[:4]):
                x = (ref - v)[:, :, :, k] * (100 if k < 3 else 1)
                x = x.mean((1, 2)) if j < 0 else x[:, j].mean(1)
                summary.append(
                    dict(
                        comparator=arm,
                        family="all" if j < 0 else names[j],
                        metric=key,
                        **ci(x),
                        p=test(x) if k == 0 else "",
                        holm="",
                    )
                )
    active = sorted(
        [
            r
            for r in summary
            if r["comparator"] in ["adam", "ridge"]
            and r["metric"] == "score"
            and r["family"] == "all"
        ],
        key=lambda r: r["p"],
    )
    active[0]["holm"] = min(1, 2 * active[0]["p"])
    active[1]["holm"] = max(active[0]["holm"], active[1]["p"])
    write("contrast", summary)
    write("motor", rows)
    write("learning", curves)
    for r in summary:
        if r["family"] == "all" and r["metric"] == "score":
            print(r["comparator"], np.round([r["mean"], r["lo"], r["hi"], r["p"]], 5))


def measure():
    a = [np.load(R / f"sense{i}.npz") for i in range(24)]
    rows = []
    for shift in (0, 1):
        for policy in ["adaptive", "filtered", "skip", "plain", "late"]:
            mat = np.array([z[policy + str(shift)] for z in a]) * 100
            for d in range(-1, 4):
                x = mat.mean((1, 2)) if d < 0 else mat[:, d].mean(1)
                for j, k in enumerate(["net", "success", "save", "harm", "tail"]):
                    rows.append(
                        dict(
                            shift=shift,
                            policy=policy,
                            delay=4 * d,
                            metric=k,
                            **ci(x[:, j]),
                        )
                    )
                if d < 0:
                    print(shift, policy, x.mean(0).round(4))
    write("sensing", rows)


def gym():
    rows = []
    for i in range(12):
        data = [json.load(open(R / f"gym{i}_{s}.json")) for s in range(1540, 1560)]
        for lag in [0, 3]:

            def values(m):
                return np.array([z["results"][m + str(lag)] for z in data]).mean(1)

            base = values("full")
            for mode in ["full", "period", "none", "adaptive", "clean"]:
                x = values(mode)
                rows.append(
                    dict(
                        task=data[0]["task"],
                        lag=lag,
                        mode=mode,
                        reward=x[:, 0].mean(),
                        orders=x[:, 1].mean(),
                        horizon=x[:, 2].mean(),
                        tail=x[:, 0].min(),
                        train_s=np.mean([z["seconds"] for z in data]),
                        **ci(x[:, 0] - base[:, 0]),
                    )
                )
    write("gym", rows)


def grid():
    rows = []
    for p in sorted(Path("grid").glob("*/*.json")):
        z = json.load(open(p))
        rows.append(
            dict(
                task=z["env"],
                algo=z["algo"],
                steps=z["total_steps"],
                success=z["eval_success"],
                noisy=z["eval_success_noisy"],
                reward=z["eval_return"],
            )
        )
    assert len(rows) == 95, len(rows)
    for p in sorted(Path("grid/branches").glob("*/*.csv")):
        z = list(csv.DictReader(open(p)))[-1]
        rows.append(
            dict(
                task=z["task"],
                algo="align_" + z["method"],
                steps=int(z["warm_steps"]) + int(z["budget_steps"]),
                success=float(z["eval_success"]),
                noisy=float(z["eval_success_noisy"]),
                reward=float(z["eval_return"]),
            )
        )
    assert len({(r["task"], r["algo"]) for r in rows}) == 125
    write("grid", rows)


def transfer():
    rows = []
    for e in ["nav", "hopper", "grasp", "graspseq", "walker"]:
        for m in names:
            a, b = np.array(
                [
                    [
                        list(
                            map(
                                float,
                                [
                                    d["eval_success"],
                                    d["eval_return"],
                                    d["eval_success_noisy"],
                                ],
                            )
                        )
                        for i in range(8410, 8430)
                        for d in [
                            json.load(open(f"neural/{k}/{e}/{m}_dense_s{i}.json"))
                        ]
                    ]
                    for k in range(2)
                ]
            )
            for l, name in enumerate(["success", "reward", "noisy"]):
                rows.append(
                    dict(
                        env=e,
                        algo=m,
                        metric=name,
                        base=a[:, l].mean(),
                        adaptive=b[:, l].mean(),
                        **ci(b[:, l] - a[:, l]),
                    )
                )
    write("neural", rows)


def longer():
    rows = []
    for e in ["nav", "hopper", "grasp", "graspseq", "walker"]:
        for m in names:
            a, b = np.array(
                [
                    [
                        list(
                            map(
                                float,
                                [
                                    d["eval_success"],
                                    d["eval_return"],
                                    d["eval_success_noisy"],
                                ],
                            )
                        )
                        for i in range(8910, 8913)
                        for d in [
                            json.load(open(f"longer/{k}/{e}/{m}_dense_s{i}.json"))
                        ]
                    ]
                    for k in range(2)
                ]
            )
            for l, name in enumerate(["success", "reward", "noisy"]):
                rows.append(
                    dict(
                        env=e,
                        algo=m,
                        metric=name,
                        base=a[:, l].mean(),
                        adaptive=b[:, l].mean(),
                        **ci(b[:, l] - a[:, l]),
                    )
                )
    write("longer", rows)


keys = ["score", "success", "tail", "return", "gate"]
names = ["ppo", "a2c", "trpo"]
if __name__ == "__main__":
    import sys

    for fn in sys.argv[1:] or ["motor", "measure", "gym", "grid", "transfer", "longer"]:
        globals()[fn]()
