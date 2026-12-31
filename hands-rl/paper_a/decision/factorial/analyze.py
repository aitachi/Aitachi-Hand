"""Paired factorial analysis. All intervals use training pairs as sampling units."""

import csv, json, itertools, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import t

for k, v in json.loads(Path("lock.json").read_text()).items():
    assert hashlib.sha256(Path(k).read_text().encode()).hexdigest() == v
z = json.loads(Path("r01/sac.json").read_text())
assert z["steps"] == 602112 and z["seed"] == 3166911 and z["updates"] == 588
keys = ["source", "shock", "delay", "reverse", "lag1", "inertia", "inventory"]
x = np.array([z["eval"][k] for k in keys]).reshape(7, 4, 10, 3)
assert np.isfinite(x).all() and (x[..., 2] >= 0).all()
assert (x[..., 1] <= x[..., 0]).all()
# first collection is before any gradient update
v = np.array(z["trace"][0][1]).reshape(4, 10, 3)
np.testing.assert_allclose(v, v[[0] * 4], atol=1e-6)
names = ["base", "actor", "reward", "both"]
contrasts = np.array([[-1, 1, 0, 0], [-1, 0, 1, 0], [0, -1, 0, 1], [1, -1, -1, 1]])
labels = ["actor vs base", "reward vs base", "both vs actor", "interaction"]


def write(file, rows):
    with open(file + ".csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


a = x.mean(0)
d = np.einsum("ij,jkl->ikl", contrasts, a)
np.testing.assert_allclose(d[3], d[2] - d[1])
rows = [["test", "net", "low", "high", "wins", "tail", "fee", "sign_flip_p"]]
sg = np.array(list(itertools.product([-1, 1], repeat=10)))
for label, b in zip(labels, d):
    u = b[:, 0]
    w = t.ppf(1 - 0.025 / 4, 9) * u.std(ddof=1) / np.sqrt(10)
    p = (np.abs(sg @ u) >= abs(u.sum()) - 1e-10).mean()
    rows.append(
        [
            label,
            u.mean(),
            u.mean() - w,
            u.mean() + w,
            int((u > 0).sum()),
            *b.mean(0)[1:],
            p,
        ]
    )
write("tests", rows)
write(
    "paired",
    [["draw", "arm", "net", "tail", "fee"]]
    + [[i, n, *a[j, i]] for j, n in enumerate(names) for i in range(10)],
)
write(
    "cells",
    [["regime", "arm", "net", "tail", "fee"]]
    + [
        [k, n, *m]
        for k, y in zip(keys + ["overall"], list(x) + [a])
        for n, m in zip(names, y.mean(1))
    ],
)
write(
    "effects",
    [["regime"] + labels]
    + [[k, *(contrasts @ y[:, :, 0].mean(1))] for k, y in zip(keys, x)],
)
print("seconds", z["seconds"])
print(Path("tests.csv").read_text(), Path("effects.csv").read_text())
