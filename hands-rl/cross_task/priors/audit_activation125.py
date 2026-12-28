"""Recover interval counts from paired cumulative counters without pooling updates as seeds."""

import csv
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def logs(tag):
    data = {}
    for line in (D / tag).read_text().splitlines():
        label, t, s, m, j, b = line.split()
        assert label == "UPDATE" and s == "1911" and (t, m, int(j)) not in data
        data[t, m, int(j)] = int(b)
    return data


a = logs("updates125.txt")
assert logs("updates121.txt").items() <= a.items()
assert len(a) == 140
rows = [["task", "limit", "updates", "total", "last4096", "last_fraction"]]
for t in ("nav", "grasp", "graspseq", "hopper", "walker"):
    for m, b in (("default", 0.01), ("tight", 0.001)):
        y = np.array([a[t, m, j] for j in range(4096, 57345, 4096)])
        z = np.diff(y, prepend=0)
        assert np.all((0 <= z) & (z <= 4096))
        print(t, b, y[-1], z[-4:], z[-4:].sum() / 16384)
        for i, v in enumerate(y):
            rows.append([t, b, (i + 1) * 4096, v, z[i], z[i] / 4096])
with (D / "activation125.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
