"""Include a method only if all five tasks and all three seeds are present."""

import csv
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
with (D / "control.csv").open() as f:
    rows = list(csv.DictReader(f))
keys = [
    "none",
    "prior",
    "noise",
    "exact",
    "delay",
    "noisy_delay",
    "shift",
    "shift_prior",
    "native",
]
out = [
    [
        "method",
        "task",
        *keys,
        "gain_prior",
        "gain_exact_over_prior",
        "gain_wrong_sign",
        "cost_1pp_net",
        "min_prior_gain",
        "max_prior_gain",
    ]
]
for m in sorted({r["method"] for r in rows}):
    panel = [r for r in rows if r["method"] == m]
    # The historical SAC-TR batch used an invalid KL estimator. Preserve
    # the raw archive for audit but never count it as an independent method.
    if m == "sac_tr":
        continue
    if len(panel) != 15:
        continue
    arr = []
    for t in ("nav", "hopper", "grasp", "graspseq", "walker"):
        r = sorted([v for v in panel if v["task"] == t], key=lambda a: a["seed"])
        assert [v["seed"] for v in r] == ["1201", "1202", "1203"]
        arr.append(np.array([[float(v[k]) for k in keys] for v in r]))
    for t, z in zip(
        ("nav", "hopper", "grasp", "graspseq", "walker", "macro"),
        [*arr, np.mean(arr, 0)],
    ):
        v = z.mean(0)
        delta = z[:, 1] - z[:, 0]
        out.append(
            [
                m,
                t,
                *[
                    round(float(x), 4)
                    for x in [
                        *v,
                        v[1] - v[0],
                        v[3] - v[1],
                        v[7] - v[6],
                        v[3] - v[1] - 1,
                        delta.min(),
                        delta.max(),
                    ]
                ],
            ]
        )
with (D / "balanced.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(out)
print((len(out) - 1) // 6, "balanced methods")
for r in out:
    if r[0] == "ppo" or (r[1] == "macro" and r[0] == "trpo"):
        print(r)
