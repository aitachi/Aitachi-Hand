"""Independent reconstruction by explicit source and target keys."""

import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t

root = Path(__file__).resolve().parent


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


blocks = read("blocks")
b = {(int(r["block"]), float(r["source"]), float(r["target"])): r for r in blocks}
assert len(b) == len(blocks) == 3200
groups = defaultdict(list)
matrix = read("matrix")
assert len(set((r["source"], r["target"]) for r in matrix)) == 25
for row in matrix:
    s, d = map(float, (row["source"], row["target"]))
    vals = []
    for i in range(128):
        a = b[i, s, d]
        c = b[i, d, d]
        for m in ("fixed", "linear", "guard", "greedy", "skip"):
            assert float(a["v_" + m]) == float(c["v_fixed"]) * float(a[m])
            assert a[m] == b[i, s, s][m]
        vals.append(
            [float(a["v_" + k]) for k in ["skip", "fixed", "greedy", "guard", "linear"]]
            + [float(c["v_" + k]) for k in ["greedy", "guard", "linear"]]
        )
    arr = np.array(vals)
    assert np.allclose(arr.mean(0), list(map(float, list(row.values())[2:-1])))
    delta = arr[:, -1] - arr[:, 4]
    assert np.isclose(delta.mean(), float(row["recovery"]))
    if s == d:
        assert not delta.any()
    else:
        groups["decline" if s > d else "increase"].append(delta)
        groups["vs_greedy"].append(arr[:, -1] - arr[:, 5])
        groups["vs_skip"].append(arr[:, -1])
for r in read("tests"):
    v = np.mean(groups[r["metric"]], axis=0)
    l, h = t.interval(
        1 - 0.05 / 4, 127, loc=v.mean(), scale=v.std(ddof=1) / np.sqrt(128)
    )
    assert np.allclose([v.mean(), l, h], list(map(float, list(r.values())[1:4])))
    assert int(r["wins"]) == sum(v > 0) and int(r["ties"]) == sum(v == 0)
print("PASS 3200 records, 25 cells, four simultaneous intervals")
