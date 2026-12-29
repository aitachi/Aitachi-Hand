"""Run after remote window replays. Keep initial and replication panels separate."""

import sys
from pathlib import Path

import numpy as np
from analyze import TASKS, D, compare, load, write

if len(sys.argv) > 1:
    raw = []
    for low in [3101, 3201]:
        for t in TASKS:
            for s in range(low, low + 10):
                with np.load(
                    Path(sys.argv[1]) / f"{t}_ppo_{s}.npz", allow_pickle=False
                ) as data:
                    raw.append([data["y"], data["length"]])
    np.savez_compressed(D / "windows.npz", data=raw)
with np.load(D / "windows.npz") as f:
    x = f["data"].reshape(2, 5, 10, 2, 4, 128)
assert (x[:, :, :, 1] > 0).all() and np.isin(x[:, :, :, 0], [0, 1]).all()
rows = []
with np.load(D / "replication.npz") as r:
    for j, panel in enumerate([load()[1][:, 3:13], r["y"].reshape(5, 10, 13, 128)]):
        y = x[j, :, :, 0].astype(float)
        assert np.array_equal(y[:, :, [0, 3]], panel[:, :, [0, 3]])
        for i, name in enumerate(TASKS + ["macro"]):
            a = y if i == 5 else y[i : i + 1]
            c = compare(a[:, :, 1], a[:, :, 2])
            rows.append(
                {
                    "panel": j + 1,
                    "task": name,
                    "prior": a[:, :, 0].mean(),
                    "early": a[:, :, 1].mean(),
                    "late": a[:, :, 2].mean(),
                    "exact": a[:, :, 3].mean(),
                    "delta": c["delta"],
                    "lo": c["lo90"],
                    "hi": c["hi90"],
                }
            )
            if i == 5:
                print(rows[-1])
write("windows", rows)
