import torch as t, numpy as np, csv, json
from pathlib import Path
from learn import compare, view, stats, forecast

t.set_default_device("cpu")
t.set_num_threads(1)
cfg = json.load(open("lock.json"))["cfg"]


def data(files, deep=False):
    xs = []
    for f in files:
        z = np.load(f)["cases"]
        if deep:
            z = z[:, 1:]
            # sensor schedule 0 or 16. Dead branches never consume their second order.
            z = np.stack(
                [
                    z[:, :, 0] / 1000,
                    z[:, :, 1] >= 1000,
                    z[:, :, 2],
                    z[:, :, 3] / 4,
                    z[:, :, 4],
                    z[:, :, 5],
                    z[:, :, 6],
                    z[:, :, 1],
                ],
                2,
            )
        else:
            z = z[:, :, [0, 1, 2, 3, 4, 5, 6, 8]]
        assert np.isfinite(z).all()
        assert np.allclose(z[:, :, 5], z[:, :1, 5]) and np.allclose(
            z[:, ::2, 6], z[:, 1::2, 6]
        )
        xs.append(z)
    a = t.tensor(np.concatenate(xs), dtype=t.float32)
    b = a[:, 0]
    x = t.stack([b[:, 2], b[:, 4], t.log1p(abs(b[:, 5]))], 1)
    h = t.cat([x[:, None, :].expand(-1, 2, -1), t.log1p(abs(a[:, ::2, 6:7]))], 2)
    return (
        x,
        h,
        a[:, :, 0],
        a[:, :, 1],
        b[:, 3] / 6,
        t.arange(len(x)),
        a[:, :, 7] if deep else a[:, 0, 7],
        None,
    )


def apply(tr, va, te, delay, deep):
    def sub(z):
        return view(z, z[4] == delay / 3)

    tr, va, te = map(sub, [tr, va, te])
    q = compare(tr, va, te, cfg, True)
    q = t.cat([q, t.arange(4).expand(len(q), 4)], 1)
    if deep:
        eligible = te[6].gather(1, 2 * (q // 2)) > 16
        q = 2 * (q // 2) + (q % 2) * eligible.long()
    return stats(te, q).numpy()


def fetch():
    def src(ids):
        return data(
            [
                f"../expiry/{task}_{i}.npz"
                for i in ids
                for task in ["walker", "hopper", "ant", "inner"]
            ]
        )

    tr, va = src(range(7)), src(range(7, 10))
    rows = []
    for d in range(2):

        def score(f):
            return apply(tr, va, data([f]), d, False)

        dev = np.stack([score(f"../expiry/fetch_{i}.npz") for i in range(10)])
        fallback = 4 + int(dev.mean(0)[4:, 0].argmax())
        modes = []
        for arm in [2, 3]:
            diff = dev[:, arm, 0] - dev[:, fallback, 0]
            use = (
                diff.mean() - 1.645 * diff.std(ddof=1) / np.sqrt(10) > 0
                and diff.min() >= -0.01
            )
            modes.append(arm if use else fallback)
        print("fetch delay", d, "fallback", fallback - 4, "accepted indices", modes)
        for i in range(20, 40):
            s = score(f"fetch_{i}.npz")
            for name, k in zip(
                [
                    "sourceStatic",
                    "greedy",
                    "weighted",
                    "targetStatic",
                    "safeGreedy",
                    "safeWeighted",
                    "skip",
                    "late",
                    "early",
                    "both",
                ],
                [0, 2, 3, fallback, *modes, 4, 5, 6, 7],
            ):
                rows.append([i, d, name, k, *s[k]])
    save("fetch.csv", "seed delay arm index net success reads tail", rows)


def save(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def deep(fresh=False):
    rows = []
    runs = []
    tasks = ["walker", "hopper", "ant"]
    for task in tasks:
        for alg in ["ppo", "sac", "td3"]:

            def file(e, j):
                return f"deep/{e}_{alg}_{38100 + j}.npz"

            for i in range(3):
                f = file(task, i)
                z = np.load(f)
                assert z["steps"] >= 600000
                a = z["cases"]
                assert a.shape == (64, 5, 7)
                runs.append(
                    [
                        task,
                        alg,
                        i,
                        int(z["steps"]),
                        int(z["updates"]),
                        float(z["seconds"]),
                        *a[:, 0, :2].mean(0),
                        int((a[:, 1, 1] <= 16).sum()),
                    ]
                )

                def source(j):
                    return data([file(e, j % 3) for e in tasks if e != task], True)

                target = "fresh/fresh_" + Path(f).name if fresh else f
                tr, va, te = source(i + 1), source(i + 2), data([target], True)
                for d in range(2):
                    v = apply(tr, va, te, d, True)
                    for name, k in zip(
                        [
                            "static",
                            "greedy",
                            "weighted",
                            "skip",
                            "late",
                            "early",
                            "both",
                        ],
                        [0, 2, 3, 4, 5, 6, 7],
                    ):
                        rows.append([task, alg, i, d, name, *v[k]])
    save(
        "motors.csv",
        "env alg seed steps updates seconds return length ended_before_late",
        runs,
    )
    save(
        "held.csv" if fresh else "transfer.csv",
        "env alg seed delay arm net success reads tail",
        rows,
    )


if __name__ == "__main__":
    fetch()
    if Path("deep").exists():
        deep()
    if len(list(Path("fresh").glob("*.npz"))) == 27:
        deep(True)
