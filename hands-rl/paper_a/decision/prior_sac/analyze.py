from run import digest
from pathlib import Path
import csv, json
import numpy as np
from scipy.stats import t

for k, v in json.loads(Path("lock.json").read_text()).items():
    assert digest(k) == v
z = json.loads(Path("r01/sac.json").read_text())
assert (z["seed"], z["steps"], z["updates"]) == (7136711, 602112, 588)
first = np.array(z["trace"][0][1]).reshape(4, 2, 20, 3)
np.testing.assert_allclose(first[::2], first[1::2], atol=1e-6)
tasks = ["source", "shock", "delay", "reverse", "lag1", "inertia", "inventory"]
names = ["plain", "actor", "prior", "both", "rule"]


def data(k):
    a = np.array(z["eval"][k]).reshape(4, 2, 20, 3)
    b = np.array(z["ref"][k]).reshape(4, 2, 20, 3)
    assert (b == b[:1]).all() and np.isfinite(a).all()
    return np.concatenate([a, b[:1]])


val = data("valid")
pick = (val[..., 0] + 0.1 * val[..., 1]).argmax(1)
raw = np.stack([data(k) for k in tasks])
x = raw[:, np.arange(5)[:, None], pick, np.arange(20), :]
assert x.shape == (7, 5, 20, 3)


def write(file, rows):
    with open(file + ".csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def contrasts(a):
    y = a.mean(0)
    u, v, w, b, q = y
    return np.stack([v - u, b - w, b - v, b - q, (b - w) - (v - u), a[2, 3] - a[2, 4]])


d = contrasts(x)
rows = [
    [
        "contrast",
        "net",
        "lower",
        "upper",
        "wins",
        "tail",
        "fees",
        "fixed_low",
        "fixed_high",
    ]
]
for i, (key, u) in enumerate(
    zip(
        [
            "actor-plain",
            "both-prior",
            "both-actor",
            "both-rule",
            "interaction",
            "degraded:both-rule",
        ],
        d,
    )
):
    net = u[:, 0]
    w = t.ppf(1 - 0.025 / 6, 19) * net.std(ddof=1) / np.sqrt(20)
    rows.append(
        [
            key,
            net.mean(),
            net.mean() - w,
            net.mean() + w,
            int((net > 0).sum()),
            *u.mean(0)[1:],
            *[contrasts(raw[:, :, j])[i, :, 0].mean() for j in (0, 1)],
        ]
    )
write("tests", rows)
write(
    "cells",
    [["regime", "arm", "net", "tail", "fee"]]
    + [
        [k, n, *b]
        for k, y in zip(tasks + ["overall"], list(x) + [x.mean(0)])
        for n, b in zip(names, y.mean(1))
    ],
)
write(
    "pairs",
    [["draw", "arm", "high_option", "net", "tail", "fee"]]
    + [
        [i, n, int(pick[j, i]), *x[:, j, i].mean(0)]
        for j, n in enumerate(names)
        for i in range(20)
    ],
)
print(z["seconds"], pick.sum(1))
for r in rows[1:]:
    print(r[0], np.round(r[1:], 5))
print("pooled", x.mean((0, 2)))
print("both-rule by regime", (x[:, 3] - x[:, 4]).mean(1))
