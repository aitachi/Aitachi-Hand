"""Matched partial training counters. Never count proposals as independent seeds."""

import csv
import itertools
from pathlib import Path

D = Path(__file__).resolve().parent


def read(name):
    out = {}
    for line in (D / name).read_text().splitlines():
        typ, t, s, m, n, b = line.split()
        key = (t, int(s), m, int(n))
        assert typ == "UPDATE" and key not in out
        out[key] = int(b)
    return out


a = read("updates131.txt")
assert len(a) == 280
for tag in (125, 128):
    assert read(f"updates{tag}.txt").items() <= a.items()
rows = [["task", "seed", "threshold", "first_block", "total", "last_four", "rate"]]
for task in ("nav", "grasp", "graspseq", "hopper", "walker"):
    for seed in (1911, 1912):
        for tag, limit in (("default", 0.01), ("tight", 0.001)):
            xs = [0] + [a[task, seed, tag, k] for k in range(4096, 57345, 4096)]
            assert all(0 <= j - i <= 4096 for i, j in itertools.pairwise(xs))
            onset = next(k * 4096 for k, x in enumerate(xs) if x)
            count = xs[-1] - xs[-5]
            rows.append([task, seed, limit, onset, xs[-1], count, count / 16384])
with (D / "onset131.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
