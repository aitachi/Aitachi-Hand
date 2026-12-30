import numpy as np, json, csv
from pathlib import Path
from scipy.stats import t


def read(p):
    return json.load(open(p))


def save(p, head, rows):
    with open(p + ".csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head.split())
        w.writerows(rows)


def summarize(a, alpha=0.05 / 2):
    mean = a.mean(0)
    h = t.ppf(1 - alpha, len(a) - 1) * a.std(0, ddof=1) / np.sqrt(len(a))
    return mean, mean - h, mean + h


rows = []
for k in range(1, 21):
    z = read(f"dev{k:02}.json")
    a = np.array(z["z"]) * 100
    d = a[:, :, 3] - a[:, :, 2]
    rows.append(
        [
            k,
            *z["cfg"],
            z["review"],
            *d[:, 0].mean(0),
            d[:, 0, 0].std(ddof=1),
            *d[:, 1:5, 0].mean(0),
        ]
    )
save(
    "review",
    "round backup boundary width regret clip rationale net success reads tail sd zero d4 d8 d12",
    rows,
)
a = np.array([read(f"pair{i:02}.json") for i in range(30)]) * 100
assert a.shape == (30, 5, 8, 4, 4) and np.isfinite(a).all()
assert np.max(abs(a[:, :, :, 2] - a[:, :1, :, 2])) < 0.0001
rows = []
for j, g in enumerate("all zero d4 d8 d12 hard asym payload".split()):
    p = a[:, 0, j, 3]
    for name, v in zip(
        "static early greedy weighted boundary regret plusBackup fullBackup".split(),
        [a[:, 0, j, k] for k in range(3)] + [a[:, k, j, 3] for k in range(5)],
    ):
        diff = p - v
        m, l, h = summarize(diff, 0.05 / 3)
        r = [
            g,
            name,
            *v.mean(0),
            *m,
            l[0],
            l[1],
            h[3],
            sum(diff[:, 0] > 0),
            sum(diff[:, 0] == 0),
        ]
        rows.append(r)
        if not j or name == "greedy":
            print(g, name, np.round(r[2:], 6))
save(
    "results",
    "group arm net success reads tail net_diff success_diff count_diff tail_diff net_lower success_lower tail_upper wins ties",
    rows,
)


def values(arr, k):
    return (
        np.array(
            [
                [float(r[f]) for f in ["net", "success", "reads", "tail"]]
                for r in arr
                if r["arm"] == k
            ]
        )
        * 100
    )


x = list(csv.DictReader(open("fetch.csv")))


def get(k):
    return values(x, k).reshape(2, 20, 4).mean(0)


y = []
for k in [
    "sourceStatic",
    "greedy",
    "weighted",
    "safeGreedy",
    "safeWeighted",
    "targetStatic",
    "late",
    "skip",
    "early",
    "both",
]:
    d = get(k) - get("greedy")
    m, l, h = summarize(d)
    y.append([k, *get(k).mean(0), *m, l[0], h[0], d[:, 0].min(), sum(d[:, 0] > 0)])
    if k in ["weighted", "safeWeighted"]:
        print(k, np.round(y[-1][1:], 5))
save(
    "reach_summary",
    "arm net success reads tail net_diff success_diff reads_diff tail_diff lo95 hi95 min_diff wins",
    y,
)
for filename in ["transfer.csv", "held.csv"]:
    if not Path(filename).exists():
        continue
    x = list(csv.DictReader(open(filename)))
    data = list(csv.DictReader(open("motors.csv")))
    rows = []
    assert len(data) == 27 and len(x) == 378
    for task in ["walker", "hopper", "ant"]:
        for alg in ["ppo", "td3", "sac"]:

            def group(a):
                return [r for r in a if r["env"] == task and r["alg"] == alg]

            def val(k):
                return values(group(x), k).reshape(3, 2, 4).mean(1)

            w = val("weighted")
            ret = np.array([float(r["return"]) for r in group(data)])
            d = w - val("greedy")
            rows.append(
                [
                    task,
                    alg,
                    ret.mean(),
                    ret.std(ddof=1),
                    *w.mean(0),
                    *d.mean(0),
                    sum(d[:, 0] > 0),
                    *(w - val("static")).mean(0)[:1],
                    d[:, 0].min(),
                    d[:, 0].max(),
                ]
            )
            print(task, alg, np.round(rows[-1][2:], 4))
    save(
        "held_summary" if filename == "held.csv" else "deep_summary",
        "env alg clean_return sd_return net success reads tail net_diff success_diff count_diff tail_diff wins vs_static worst best",
        rows,
    )
a = np.array([read(f"confirm{i:02}.json") for i in range(30, 90)]) * 100
assert a.shape == (60, 8, 4, 4) and np.isfinite(a).all()
rows = []
for j, g in enumerate("all zero d4 d8 d12 hard asym payload".split()):
    v = a[:, j, 3]
    diff = v - a[:, j, 2]
    m, l, h = summarize(diff, 0.05 / 3)
    rows.append([g, *v.mean(0), *m, l[0], l[1], h[3], sum(diff[:, 0] > 0)])
    print(g, np.round(rows[-1][1:], 6))
save(
    "replica",
    "group net success reads tail net_diff success_diff count_diff tail_diff net_lower success_lower tail_upper wins",
    rows,
)
if Path("attribute.csv").exists():
    a = np.loadtxt("attribute.csv", delimiter=",", skiprows=1)
    if len(a) == 120:
        assert np.allclose(a[:, 2], a[:, 3] + a[:, 4], atol=1.0e-6)
        print("Attribution", summarize(a.reshape(30, 4, 7).mean(1)[:, 2:6]))
