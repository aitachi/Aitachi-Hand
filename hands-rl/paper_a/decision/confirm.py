"""Locked six-contrast family plus descriptive diagnostics."""

from stats import read, save, ci
import numpy as np

c, n, a = read(20)
assert a.shape == (9, 96, 19, 3)
fixed = [
    "small",
    "medium",
    "rich",
    "medium",
    "small",
    "medium",
    "medium",
    "medium",
    "medium",
]
dev, arms, z = read(19)
assert fixed[:7] == [arms[1 + j] for j in z[:, :, 1:4, 0].mean(1).argmax(1)]
assert 1 + z[:, :, 1:4, 0].mean((0, 1)).argmax() == arms.index("medium")
v = a[:, :, n.index("veto")]
refs = {
    "mse": a[:, :, n.index("mse")],
    "fixed": np.stack([a[i, :, n.index(k)] for i, k in enumerate(fixed)]),
    "bound": a[:, :, n.index("bound")],
}
rows = []
for label, sl in [("familiar", slice(0, 7)), ("unseen", slice(7, 9))]:
    for k, b in refs.items():
        d = (v[sl, :, 0] - b[sl, :, 0]).mean(0)
        rows.append(
            [
                label,
                k,
                *ci(d, 0.05 / 6),
                int((d == 0).sum()),
                (v[sl, :, 1] - b[sl, :, 1]).mean(),
            ]
        )
save("primary.csv", "group ref diff low high wins ties tail", rows)
with np.load("r20.npz") as bank:
    out = []
    for j, task in enumerate(c["tasks"]):
        choices = bank[task + "_choices"]
        rate = (abs(choices[:, :, :, 0] - choices[:, :, :, -2]).sum(2) > 1e-6).mean()
        out.append(
            [
                task,
                fixed[j],
                rate,
                v[j, :, 0].mean(),
                *[np.mean(v[j, :, 0] - b[j, :, 0]) for b in refs.values()],
                (v[j, :, 2] - refs["mse"][j, :, 2]).mean(),
                v[j, :, 2].mean(),
            ]
        )
save(
    "tasks.csv",
    "task fixed movement value vs_mse vs_fixed vs_bound positive_delta positive_count",
    out,
)
