from pathlib import Path
import numpy as np, json, csv
from scipy.stats import t


def load(p):
    return json.loads(Path(p).read_text())


D = [load("test%02d.json" % i) for i in range(30)]
assert [v["seed"] for v in D] == list(range(30))
groups = "all d0 d4 d8 d12 hard asymmetric payload jump other".split()
names = "net success reads shortfall score early late cvar".split()
Z = {k: np.array([d["rows"][k][1] for d in D]) * 100 for k in D[0]["rows"]}
rows = []
for k, v in Z.items():
    assert v.shape == (30, 10, 8) and np.isfinite(v).all()
    assert np.allclose(v[:, :, 0], v[:, :, 4] - 0.01 * v[:, :, 2], atol=0.0001)
    assert np.allclose(v[:, :, 2], v[:, :, 5] + v[:, :, 6], atol=0.0001)
    assert np.allclose(v[:, 0], v[:, 1:5].mean(1), atol=0.0001) or np.allclose(
        v[:, 0, :7], v[:, 1:5, :7].mean(1), atol=0.0001
    )
    for j, g in enumerate(groups):
        a = (Z["safe_joint"] - v)[:, j]
        m = a.mean(0)
        h = t.ppf(1 - 0.05 / 6, 29) * a.std(0, ddof=1) / np.sqrt(30)
        rows.append(
            [
                g,
                k,
                *v[:, j].mean(0),
                *m[[0, 1, 7]],
                m[0] - h[0],
                m[1] - h[1],
                m[7] + h[7],
            ]
        )
        if j == 0 or k == "safe_greedy":
            print(
                g,
                k,
                v[:, j].mean(0)[[0, 1, 2, 7]].round(4),
                m[[0, 1, 7]].round(4),
                np.array(rows[-1][-3:]).round(4),
            )
with open("summary.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "group",
            "arm",
            *names,
            "delta_net",
            "delta_success",
            "delta_tail",
            "low_net",
            "low_success",
            "high_tail",
        ]
    )
    w.writerows(rows)
with open("review.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "round",
            "configuration",
            "rationale",
            "net",
            "success",
            "reads",
            "tail",
            "sd_net",
            "d0",
            "d4",
            "d8",
            "d12",
        ]
    )
    for i in range(1, 21):
        r = load("r%02d.json" % i)
        a = (
            np.array([np.array(x["joint"][1]) - x["greedy"][1] for x in r["rows"]])
            * 100
        )
        w.writerow(
            [
                i,
                r["cfg"],
                r["reason"],
                *a[:, 0, [0, 1, 2, 7]].mean(0),
                a[:, 0, 0].std(ddof=1),
                *a[:, 1:5, 0].mean(0),
            ]
        )
