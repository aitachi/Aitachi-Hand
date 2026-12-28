"""Matched partial training counters. Never count proposals as independent seeds."""

import csv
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


a = read("updates128.txt")
b = read("updates125.txt")
assert len(a) == 132
assert read("updates127.txt").items() <= a.items()
rows = [
    [
        "task",
        "seed",
        "threshold",
        "cutoff",
        "first_active_block_end",
        "total",
        "last_block",
    ]
]
for task, lim in (
    ("nav", 32768),
    ("grasp", 32768),
    ("hopper", 32768),
    ("walker", 32768),
    ("graspseq", 4096),
):
    for s in (1911, 1912):
        for tag, limit in (("default", 0.01), ("tight", 0.001)):
            prev = 0
            onset = None
            for n in range(4096, lim + 1, 4096):
                key = task, s, tag, n
                if s == 1911:
                    assert a[key] == b[key]
                delta = a[key] - prev
                assert 0 <= delta <= 4096
                if delta and onset is None:
                    onset = n
                prev = a[key]
            rows.append([task, s, limit, lim, onset, prev, delta])
            print(rows[-1])
with (D / "onset128.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
