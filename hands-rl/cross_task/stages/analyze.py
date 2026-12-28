"""Validate complete cells, retain paired episode data, and use training seeds as blocks."""

import csv
import gzip
import itertools
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
tasks = ["nav", "hopper", "grasp", "graspseq", "walker"]
methods = [
    "ppo",
    "ppo_kl",
    "ppo_rb",
    "tr_ppo_rb",
    "espo",
    "ppg",
    "trpo",
    "a2c",
    "grpo",
    "dapo",
    "sac",
    "td3",
    "sac_tr",
    "ppo_ent",
    "ppo_novc",
    "es",
    "acer",
    "ppo_e01",
    "ppo_e03",
]
branches = [
    "align_" + x
    for x in ["frozen", "ppo", "token", "token_free", "recap", "unconditional"]
]
arms = [
    "none",
    "early",
    "late",
    "both",
    "placebo",
    "shamE",
    "shamL",
    "scaled",
    "native",
]


def paired(a):
    x = np.asarray(a, dtype=float)
    masks = np.array(list(itertools.product([-1, 1], repeat=len(x))))
    p = (abs(masks @ x) >= abs(x.sum()) - 1e-10).mean()
    return [round(v, 5) for v in (x.mean(), x.min(), x.max(), p)]


def table(name, rows):
    with (D / name).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows(rows)


def read():
    f = D / "episodes.json.gz"
    if len(sys.argv) > 1:
        paths = sorted(Path(sys.argv[1]).glob("*/*.json"))
        raw = [[int(x.parent.name), *json.loads(x.read_text())] for x in paths]
        assert len(raw) == 375, len(raw)
        f.write_bytes(
            gzip.compress(
                json.dumps(raw, separators=(",", ":"), allow_nan=False).encode(),
                mtime=0,
            )
        )
    return json.loads(gzip.decompress(f.read_bytes()))


data = {}
rows = [
    [
        "panel",
        "task",
        "method",
        "seed",
        "steps",
        *arms,
        "late_eligible",
        "E_only",
        "L_only",
    ]
]
for budget, t, m, s, steps, values in read():
    panel = "screen" if budget == 16384 else "full"
    labels = branches if m == "branches" else [m]
    assert len(labels) == len(values)
    for name, v in zip(labels, values):
        key = panel, t, name, s
        assert key not in data
        for a in v.values():
            assert np.shape(a) == (9, 64) and np.isfinite(a).all() and a[3] == a[7]
        ok = np.array(v["ok"])
        assert np.isin(ok, [0, 1]).all()
        data[key] = ok.mean(1) * 100
        n = 16384 if name == "align_frozen" else steps
        rows.append(
            [
                *key,
                n,
                *data[key],
                sum(x > 8 for x in v["length"][0]),
                int(sum(ok[1] > ok[2])),
                int(sum(ok[1] < ok[2])),
            ]
        )
table("rates.csv", rows)
out = [["panel", "task", "method", "contrast_pp", "mean", "min", "max", "signflip_p"]]
for panel, names, seeds in [
    ("screen", methods + branches, [101, 202, 303]),
    ("full", ["ppo", "drift", "trpo"], [101, 202, 303, 404, 505]),
]:
    for t in tasks:
        for m in names:
            a = np.stack([data[panel, t, m, s] for s in seeds])
            for l, r in [(1, 2), (1, 5), (2, 6), (1, 0), (2, 0), (3, 0), (7, 8)]:
                out.append(
                    [panel, t, m, arms[l] + "-" + arms[r], *paired(a[:, l] - a[:, r])]
                )
            if m == "drift":
                base = np.stack([data[panel, t, "ppo", s] for s in seeds])
                for j in [0, 8]:
                    out.append(
                        [panel, t, m, arms[j] + "-ppo", *paired(a[:, j] - base[:, j])]
                    )
            if panel == "full":
                print(t, m, a.mean(0).round(2))
assert len(data) == 450
table("contrasts.csv", out)
raw = json.loads((D / "../../geometry/window.json").read_text())
groups = []
for seed in range(11, 111, 11):
    items = [r for s, d, rs in raw if s == seed for r in rs]
    assert len(items) == len({tuple(x[0]) for x in items}) == 105
    assert all(x[2][0] == x[2][1] == x[2][2] == x[2][3] for x in items if x[0][1] == 0)
    groups.append([x[2] for x in sorted(items)])
z = np.array(groups)
print("ORCA", z[:, :, :, 0].sum((0, 1)), np.unique(z[:, :, :, 1], return_counts=True))
for l, r in [(1, 2), (1, 4), (2, 5), (3, 0), (1, 0), (2, 0)]:
    print(l, r, paired((z[:, :, l, 0] - z[:, :, r, 0]).mean(1) * 100))
print("diameter strata", z[:, :, :, 0].reshape(10, 7, 15, 6).sum((0, 2)))
print("friction strata", z[:, :, :, 0].reshape(10, 7, 5, 3, 6).sum((0, 1, 3)))
