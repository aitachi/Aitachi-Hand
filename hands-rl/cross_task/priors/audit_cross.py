"""Separate policy and placement cohorts on the common fillet90 grid."""

import csv
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
records = {}
for name, base in [
    ("latency", 112000000),
    ("profile_wait", 114000000),
    ("cross_wait", None),
]:
    for rank in range(2):
        rows = json.loads((D / f"../../geometry/{name}_{rank}.json").read_text())
        for key, v, *_ in rows:
            s, d, k, i, j = key[:5]
            if d not in (27, 28, 29) or k != "fillet90":
                continue
            tag = (s, d, base or key[5], i, j)
            assert tag not in records
            if name == "latency":
                v = v[1:9]
            assert len(v) == 8 and all(r[0] in [0, 1] for r in v)
            records[tag] = [r[0] for r in v]
assert len(records) == 672
rng = np.random.default_rng(115)
seeds = [[11, 33, 66, 99], [22, 44, 77, 110]]
w = rng.multinomial(4, [0.25] * 4, (2, 50000)) / 4
result = [["contrast", "delta_pp", "lo", "hi"]]
values = {}
loc = {}


def summarize(key, x):
    a, b = x
    values[key] = x
    row = [key, a, *np.percentile(b, [2.5, 97.5])]
    print(key, np.round(row[1:], 3))
    result.append(row)


for idx, (base, n) in enumerate([(112000000, 4), (114000000, 3)]):
    pos = rng.multinomial(n, [1 / n] * n, (50000, 3)) / n
    for si, group in enumerate(seeds):
        x = np.array(
            [
                records[s, d, base, i, j]
                for s in group
                for d in [27, 28, 29]
                for i in range(n)
                for j in range(4)
            ]
        ).reshape(4, 3, n, 4, 4, 2)
        a = np.diff(x, axis=-1).mean((3, 4, 5)) * 100
        loc[si, idx] = a.mean(0)
        print(
            "low/high passes",
            x.sum((0, 1, 2, 3, 4)),
            "by seed",
            a.mean((1, 2)).round(2),
        )
        summarize(
            f"S{si}P{idx}", (a.mean(), np.einsum("ns,sdi,ndi->n", w[si], a, pos) / 3)
        )
for name, coeff in [
    ("policy", [-0.5, -0.5, 0.5, 0.5]),
    ("placement", [-0.5, 0.5, -0.5, 0.5]),
    ("interaction", [1, -1, -1, 1]),
]:
    summarize(
        name,
        tuple(
            sum(a * b for a, b in zip(coeff, v))
            for v in zip(*(values[k] for k in sorted(values) if k.startswith("S")))
        ),
    )
# Conditional exchangeability test, labels permuted only within diameter.
z = np.concatenate([0.5 * (loc[0, j] + loc[1, j]) for j in (0, 1)], axis=1)


def contrasts(x):
    return np.array(
        [x[list(a)].mean() - np.delete(x, a).mean() for a in combinations(range(7), 3)]
    )


null = np.array(list(product(*map(contrasts, z)))).mean(1)
obs = z[:, 4:].mean() - z[:, :4].mean()
assert np.isclose(obs, values["placement"][0])
print(
    "exact two-sided",
    sum(abs(null) >= abs(obs) - 1e-10),
    len(null),
    "locations",
    z.round(1),
)

fresh = {}
for rank in (0, 1):
    for (seed, d, k, i, j, base), v in json.loads(
        (D / f"../../geometry/fresh_wait_{rank}.json").read_text()
    ):
        key = seed, d, i, j
        assert (
            i % 2 == rank and key not in fresh and base == 116000000 and k == "fillet90"
        )
        assert len(v) == 8 and all(t[0] in (0, 1) for t in v)
        fresh[key] = [t[0] for t in v]
assert len(fresh) == 384
x = np.array(
    [
        fresh[s, d, i, j]
        for s in (55, 88)
        for d in (27, 28, 29)
        for i in range(16)
        for j in range(4)
    ]
).reshape(2, 3, 16, 4, 4, 2)
a = np.diff(x, axis=-1).mean((3, 4, 5)) * 100
z = a.mean(0)
b = rng.multinomial(16, [1 / 16] * 16, (50000, 3)) / 16
print(
    "counts",
    x.sum((0, 1, 2, 3, 4)),
    "pos/neg/zero",
    (z > 0).sum(),
    (z < 0).sum(),
    (z == 0).sum(),
    "by seed",
    a.mean((1, 2)),
    "by diameter",
    z.mean(1),
    "hosts",
    z[:, ::2].mean(),
    z[:, 1::2].mean(),
)
summarize("fresh_fixed_policies", (z.mean(), np.einsum("di,ndi->n", z, b) / 3))
with (D / "cross_wait.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(result)
