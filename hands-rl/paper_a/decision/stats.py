"""Summarize only the specified round. Seed-level replication."""

import numpy as np, csv, json, sys
from scipy.stats import t
from pathlib import Path


def save(file, header, rows):
    with open(file, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def ci(x, alpha=0.05):
    m = x.mean()
    radius = t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - radius, m + radius, int((x > 0).sum())


def deep():
    rows = []
    summary = []
    for task in ["pendulum", "hopper"]:
        for algo in ["ppo", "sac", "td3"]:
            y = []
            for i in range(62100, 62103):
                pair = []
                for arm in ["plain", "project"]:
                    with np.load(f"runs/{arm}_{task}_{algo}_{i}.npz") as r:
                        assert all(np.isfinite(a).all() for a in r.values())
                        assert r["steps"] == (600064 if algo == "ppo" else 600000)
                        assert (r["calls"] > 0) == (arm == "project")
                        assert r["returns"].shape == (16, 2)
                        ret = r["returns"].mean()
                        rows.append(
                            [
                                task,
                                algo,
                                i,
                                arm,
                                ret,
                                int(r["steps"]),
                                int(r["calls"]),
                                int(r["updates"]),
                                float(r["seconds"]),
                            ]
                        )
                        pair.append(ret)
                y.append(pair)
            a, b = np.array(y).T
            summary.append([task, algo, a.mean(), b.mean(), *ci(b - a)])
            print(task, algo, np.round(summary[-1][2:], 2))
    save("r01.csv", "task algo seed arm value steps loss_calls updates seconds", rows)
    save("r01_stats.csv", "task algo plain project diff lo hi wins", summary)


def read(n):
    cfg = json.loads(Path(f"r{n:02}.json").read_text(encoding="utf8"))
    data = list(csv.DictReader(open(f"r{n:02}.csv")))
    names = list(dict.fromkeys(r["arm"] for r in data))
    ns = cfg.get("seeds", 16)
    tasks = cfg["tasks"]
    assert len(data) == len(tasks) * ns * len(names)
    a = np.zeros((len(tasks), ns, len(names), 3))
    seen = set()
    for j, r in enumerate(data):
        seed = int(r["seed"])
        assert (seed, r["arm"]) not in seen
        seen.add((seed, r["arm"]))
        idx = (tasks.index(r["task"]), seed % 1000, names.index(r["arm"]))
        assert idx == np.unravel_index(j, a.shape[:3])
        a[idx] = [float(r[k]) for k in ("return", "lower_tail", "positive_actions")]
    assert np.isfinite(a).all()
    return cfg, names, a


def review(n):
    cfg, names, a = read(n)
    tasks = cfg["tasks"]
    candidate = cfg["target"]
    summaries = []
    for task, z in zip(tasks + ["mean"], [*a, a.mean(0)]):
        c = z[:, names.index(candidate)]
        for j, name in enumerate(names):
            y = z[:, j]
            stats = ci(c[:, 0] - y[:, 0])
            summaries.append(
                [
                    task,
                    candidate,
                    name,
                    c[:, 0].mean(),
                    y[:, 0].mean(),
                    *stats,
                    (c[:, 1] - y[:, 1]).mean(),
                    (c[:, 2] - y[:, 2]).mean(),
                ]
            )
        print(
            task,
            "best",
            names[z[:, :, 0].mean(0).argmax()],
            "vs full, mse, sign",
            np.round(
                [
                    (c[:, 0] - z[:, names.index(k), 0]).mean()
                    for k in ["full", "mse", "sign"]
                ],
                6,
            ),
        )
    save(
        f"r{n:02}_stats.csv",
        "task target ref value baseline diff low high wins tail_diff action_diff",
        summaries,
    )
    print(
        "average differences",
        [(r[2], round(r[5], 6)) for r in summaries if r[0] == "mean"],
    )
    for r in summaries:
        if r[0] == "mean" and r[2] == cfg.get("reference", "full"):
            print("reference", r[2], np.round(r[5:], 6))


if __name__ == "__main__":
    n = int(sys.argv[1])
    if n == 1:
        deep()
    else:
        review(n)
