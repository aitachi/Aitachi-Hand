"""Report seed blocks, never treat evaluation resets as independent training replicates."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
tasks = ("nav", "grasp", "graspseq", "hopper", "walker")
seeds = (1201, 1202, 1203)
methods = ("sac", "sac_tr")


def validate(records):
    out = {}
    for (task, m, s, n, v), stats in records:
        k = task, m, s
        assert k not in out and task in tasks and m in methods and s in seeds
        assert n == dict(zip(tasks, (400000, 500032, 800000, 600000, 600000)))[task]
        assert len(v) == 1 and np.isin(v[0]["ok"], [0, 1]).all()
        for z in v[0].values():
            assert np.shape(z) == (9, 64) and np.isfinite(z).all() and z[3] == z[8]
        assert stats and np.isfinite(list(stats.values())).all()
        if m == "sac_tr":
            assert stats["tr_updates"] == (n // 64 - 62) * 16
            assert (
                0
                <= stats["tr_rejections"]
                <= stats["tr_backtracks_total"]
                <= stats["tr_updates"]
            )
            assert 0 <= stats["tr_max_accepted"] <= 0.01
        out[k] = v[0], stats
    return out


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


full = validate(read(D / "fix118.json.gz"))
assert len(full) == 30
path = D / "half133.json.gz"
if len(sys.argv) > 1:
    records = []
    for p in sorted(Path(sys.argv[1]).glob("*/*.json")):
        a = json.loads(p.read_text())
        t, m, s, n, _ = a
        assert json.loads(p.with_suffix(".rates").read_text()) == [
            0.00015,
            0.0003,
            0.0003,
        ]
        meta = json.loads((p.parent / "raw" / t / f"{m}_dense_s{s}.json").read_text())
        assert [meta[k] for k in ("env", "algo", "seed", "total_steps")] == a[:4]
        records.append([a, meta["last_train_metrics"]])
    assert records
    half = validate(records)
    if path.exists():
        for k, v in validate(read(path)).items():
            assert half[k] == v
    path.write_bytes(
        gzip.compress(
            json.dumps(records, allow_nan=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
else:
    half = validate(read(path)) if path.exists() else {}
print("half", len(half))
rows = [
    [
        "actor_lr",
        "arm",
        "task",
        "sac",
        "tr",
        "delta_pp",
        "seed1201",
        "seed1202",
        "seed1203",
        "min_leave_one_out",
        "max_leave_one_out",
    ]
]
for lr, grid in ((0.0003, full), (0.00015, half)):
    if len(grid) != 30:
        continue
    stats = [grid[t, "sac_tr", s][1] for t in tasks for s in seeds]
    print(
        lr,
        [
            sum(z[k] for z in stats)
            for k in ("tr_backtracks_total", "tr_updates", "tr_rejections")
        ],
    )
    for idx, label in (
        (8, "native"),
        (1, "prior"),
        (0, "uncompensated"),
        (7, "reversed"),
    ):
        r = np.array(
            [
                [
                    [np.mean(grid[t, m, s][0]["ok"][idx]) * 100 for m in methods]
                    for s in seeds
                ]
                for t in tasks
            ]
        )
        for task, v in zip((*tasks, "macro"), [*r, r.mean(0)]):
            d = v[:, 1] - v[:, 0]
            loo = (d.sum() - d) / 2
            rows.append(
                [lr, label, task, *v.mean(0), d.mean(), *d, loo.min(), loo.max()]
            )
            if task == "macro" or idx == 8:
                print(label, task, np.round(rows[-1][3:], 3))
with (D / "cpu133.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
