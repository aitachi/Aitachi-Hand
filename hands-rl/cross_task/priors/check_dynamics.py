"""Hopper batch and fixed-action checks; paired impulse decomposition."""

import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
l, w = [
    json.loads((D / f"fixture/diverge_{tag}.json").read_text())
    for tag in ("linux", "windows")
]
actions = np.load(D / "fixture/fixed_actions.npy", allow_pickle=False)
assert np.shape(actions)[:2] == (60, 128)
for i in (0, 1, 2):
    print("mode", i, [(r[i][1][-1], r[i][2][-1]) for r in (l, w)])
    for j in (0, 1):
        left, right = [np.array([t[j] for t in a[i][0]]) for a in (l, w)]
        dif = np.abs(left - right).max(1)
        print("obs/action", j, np.flatnonzero(dif)[:1], dif[:50].max())
        if i == 1 and j == 1:
            assert np.array_equal(left, actions[:, -1]) and np.array_equal(left, right)
assert l[0][1:] == l[1][1:]
rows = json.loads((D / "../../handoff/impulse.json").read_text())
assert len(rows) == len({tuple(r[0][0]) for r in rows}) == 36
for i in range(5):
    arm = [out[i + 1] for out, tr in rows]
    assert all(
        tr[i][0][0] == 180 and tr[i][1][0] == out[i + 1]["steps"] - 640
        for out, tr in rows
    )
    v = np.array([tr[i][0] for out, tr in rows])
    assert (v[:, 5] <= v[:, 4] + 1e-12).all()
    signed = v[:, 1:4].sum(1)
    print(
        i,
        sum(r["ok"] for r in arm),
        sum(r["peak"] >= 6 for r in arm),
        sum(r["steps"] == 4060 and r["min_pairs"] >= 2 for r in arm),
        np.median([r["spin"] for r in arm]),
        "impulses uNms",
        np.median(np.column_stack((signed, v[:, 4:6])) * 1e6, axis=0),
        "support",
        np.median(v[:, 6]),
    )


point = json.loads((D / "../../handoff/point.json").read_text())
assert len(point) == len(rows)
assert all(row[0] == r[0][0] for row, r in zip(point, rows))
print("MuJoCo point-only medians", np.median([row[1:] for row in point], axis=0) * 1e6)
assert l[1] == w[1]
assert l[0][0][0][0] == w[0][0][0][0]
print("first action gap", max(abs(np.subtract(l[0][0][0][1], w[0][0][0][1]))))
