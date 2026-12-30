import numpy as np, csv, json
from scipy.stats import t
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text())


def report(name, header, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


ext = list(csv.DictReader(open("external.csv")))
assert len(ext) == 700
rows = []
for task in "walker hopper ant fetch inner orca".split():
    inputs = [np.load(f"{task}_{i}.npz") for i in range(10)]
    steps = sum(int(p["trainsteps"]) for p in inputs)
    trace = np.array([p["trace"] for p in inputs])
    ctx = np.concatenate([p["cases"] for p in inputs])
    print(
        task,
        steps,
        trace[:, 0].mean().round(4),
        trace[:, -1].mean().round(4),
        ctx[:, :, 8].min(),
        ctx[:, :, 1].sum(),
    )
    if task == "orca":
        continue
    for split in ["local", "transfer"]:

        def arm(a):
            return np.array(
                [
                    [float(v[k]) for k in ["net", "success", "reads", "d0", "delayed"]]
                    for v in ext
                    if v["arm"] == a and v["task"] == task and v["split"] == split
                ]
            )

        a, b = arm("joint"), arm("greedy")
        assert np.array_equal(a[:, 3], b[:, 3])
        diff = (a - b) * 100
        r = [
            task,
            split,
            steps,
            *a.mean(0)[:3] * 100,
            *diff.mean(0)[:3],
            int((diff[:, 0] > 0).sum()),
            int((diff[:, 0] == 0).sum()),
            (a[:, 0] - arm("late")[:, 0]).mean() * 100,
            (a[:, 0] - arm("static")[:, 0]).mean() * 100,
            diff[:, 0].min(),
            diff[:, 0].max(),
        ]
        rows.append(r)
        print(split, np.round(r[3:], 5))
report(
    "transfer",
    "task split trainsteps net success reads vs_greedy success_diff reads_diff wins ties vs_late vs_static worst best",
    rows,
)
R = []
for i in range(1, 21):
    v = read(f"r{i:02}.json")
    a = np.array([np.array(q["joint"][1]) - q["greedy"][1] for q in v["rows"]]) * 100
    R.append(
        [
            i,
            v["cfg"][8:],
            v["reason"],
            *a.mean(0)[0, [0, 1, 2, 7]],
            a[:, 0, 0].std(ddof=1),
            *a.mean(0)[1:5, 0],
        ]
    )
report("review", "round params rationale net success reads cvar sd d0 d4 d8 d12", R)
Z = [read(f"primary/test{i:02}.json") for i in range(30)]
assert [z["seed"] for z in Z] == list(range(30))
for k in ["brier", "constant"]:
    print(k, np.mean([z["rows"][k] for z in Z], 0))
A = {
    k: np.array([z["rows"][k][1] for z in Z]) * 100
    for k in Z[0]["rows"]
    if k not in ["brier", "constant"]
}
assert np.allclose(A["joint"][:, 1], A["greedy"][:, 1], atol=0.0001)
rows = []
for k, x in A.items():
    assert np.isfinite(x).all() and np.allclose(
        x[:, :, 0], x[:, :, 4] - 0.01 * x[:, :, 2], atol=0.0001
    )
    for j, g in enumerate(
        "all d0 d4 d8 d12 hard asymmetric payload mechanical other".split()
    ):
        d = (A["joint"] - x)[:, j]
        m = d.mean(0)
        h = t.ppf(1 - 0.05 / 3, 29) * d.std(0, ddof=1) / np.sqrt(30)
        r = [
            g,
            k,
            *x[:, j].mean(0)[[0, 1, 2, 7]],
            *m[[0, 1, 2, 7]],
            m[0] - h[0],
            m[1] - h[1],
            m[7] + h[7],
            int((d[:, 0] > 0).sum()),
        ]
        rows.append(r)
        if j == 0 or k == "greedy":
            print(g, k, np.round(r[2:], 6))
report(
    "summary",
    "group arm net success reads cvar delta_net delta_success delta_reads delta_tail lo_net lo_success hi_tail wins",
    rows,
)
