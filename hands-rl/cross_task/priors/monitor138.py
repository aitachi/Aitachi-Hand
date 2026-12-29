"""Audit an uninterrupted hold137 log segment without reading reward or success."""

import sys
from pathlib import Path

steps = {
    "nav": 400000,
    "grasp": 500032,
    "graspseq": 800000,
    "walker": 600000,
    "hopper": 600000,
}
jobs = {
    (t, str(s), a): (n // 64 - 62) * 16
    for s in range(2011, 2017)
    for t, n in steps.items()
    for a in ["tight", "default"]
}
seen = {}
done = set()
for row in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    assert not any(x in row for x in ["Traceback", "Error", "Killed"]), row
    if not row.startswith(("UPDATE ", "DONE ")):
        continue
    event, task, seed, arm, u, b = row.split()
    key = task, seed, arm
    u, b = int(u), int(b.removesuffix(".0"))
    prev, old = seen.get(key, (0, 0))
    assert key not in done and prev <= u <= jobs[key] and 0 <= b - old <= u - prev, row
    if event == "DONE":
        assert u == jobs[key]
        done.add(key)
    else:
        assert u == (16 if not prev else (prev // 4096 + 1) * 4096), row
    seen[key] = u, b
assert seen
print(
    "started",
    len(seen),
    "complete",
    len(done),
    "planned",
    len(jobs),
    "logged proposal lower bound",
    sum(v[0] for v in seen.values()),
    "of",
    sum(jobs.values()),
)
