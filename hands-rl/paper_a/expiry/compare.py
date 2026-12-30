from pathlib import Path
import csv, json, numpy as np

D = list(csv.DictReader(open("calibration.csv")))
for k in ["0", "1"]:
    s = np.array(
        [
            [float(r[v]) for v in ["n", "pred", "real", "brier"]]
            for r in D
            if r["target"] == k
        ]
    )
    print(
        k,
        s[:, 0].sum(),
        np.average(s[:, 1:], axis=0, weights=s[:, 0]),
        np.average(abs(s[:, 1] - s[:, 2]), weights=s[:, 0]),
    )
for i in [10, 20]:
    a = []
    for j in range(i, i + 10):
        p = Path(f"replicas/test{j:02}.json")
        if not p.exists():
            continue

        def gap(q):
            r = json.loads(q.read_text())["rows"]
            return 100 * (r["joint"][1][0][0] - r["greedy"][1][0][0])

        a.append([gap(p), gap(Path("primary") / p.name)])
    if a:
        print(i, len(a), np.mean(a, 0), np.max(abs(np.diff(a))))

a = np.loadtxt("oracle.csv", delimiter=",", skiprows=1).reshape(30, 2, -1)
from scipy.stats import t

print(a.mean(0))
for d in [
    a[:, 1, 4] - a[:, 0, 4],
    100 * (a[:, 1, 8] - a[:, 0, 8]),
    100 * (a[:, 1, 8] - a[:, 1, 5]),
    100 * (a[:, 1, 5] - a[:, 0, 5]),
]:
    print(d.mean(), t.ppf(0.975, 29) * d.std(ddof=1) / np.sqrt(30))
