"""Paired physical and runtime summaries. Costs are assumed, never measured."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def write(file, rows):
    with (D / file).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def read(p):
    return json.loads(p.read_text())


arms = [
    "nominal",
    "prior",
    "exact",
    "noise",
    "delay",
    "both",
    "net_only",
    "prior_no_net",
    "exact_no_net",
    "neutral",
    "prior_net",
    "prior_feedback",
]
out = [["panel", "stratum", "n", *arms, "exact_only", "prior_only", "interaction_pp"]]
costs = [["panel", "arm", "cost_pp", "net_minus_prior_pp"]]
for part, n in enumerate([432, 180, 324]):
    a = read(D / f"../../geometry/sense_{part}.json")
    assert len(a) == n
    strata = [("all", a)]
    for k in (1, 2, 4):
        for v in sorted({key[k] for key, rs in a}):
            strata.append(
                (
                    ["seed", "mm", "profile", "id", "material"][k] + "_" + str(v),
                    [r for r in a if r[0][k] == v],
                )
            )
    for name, rows in strata:
        x = np.array([[v[0] for v in rs] for _, rs in rows], int)
        assert np.isin(x, [0, 1]).all()
        interaction = x[:, 2] - x[:, 6] - x[:, 8] + x[:, 9]
        row = [
            part,
            name,
            len(rows),
            *x.sum(0),
            sum(x[:, 2] > x[:, 1]),
            sum(x[:, 2] < x[:, 1]),
            round(100 * interaction.mean(), 4),
        ]
        out.append(row)
        if name == "all":
            print(list(map(str, row)))
            for j in [2, 3, 4, 5]:
                for c in [0, 0.25, 0.5, 1, 2, 5]:
                    costs.append(
                        [
                            part,
                            arms[j],
                            c,
                            round(100 * (x[:, j] - x[:, 1]).mean() - c, 4),
                        ]
                    )
write("sense.csv", out)
write("cost.csv", costs)
engine = [
    [
        "panel",
        "arm",
        "success",
        "support_full",
        "overload",
        "median_spin",
        "median_slip_mm",
        "median_peak",
    ]
]
for panel, arms in [
    ("compliance", ["mu", "default", "1000", "3000"]),
    ("mechanism", ["mu", "default", "default_zero", "1000", "1000_zero"]),
]:
    a = read(D / f"../../handoff/{panel}.json")
    assert len(a) == len({tuple(r[0]) for r in a}) == 36
    for i, name in enumerate(arms, 1):
        z = [r[i] for r in a]
        assert len(z) == 36
        engine.append(
            [
                panel,
                name,
                sum(r["ok"] for r in z),
                sum(r["steps"] == 4060 and r["min_pairs"] >= 2 for r in z),
                sum(r["peak"] >= 6 for r in z),
                round(float(np.median([r["spin"] for r in z])), 3),
                round(float(np.median([r["slip"] * 1000 for r in z])), 3),
                round(float(np.median([r["peak"] for r in z])), 3),
            ]
        )
write("engines.csv", engine)
fb = read(D / "../../geometry/fallback.json")
assert len(fb) == len({tuple(k) for k, v in fb}) == 180
x = np.array([[v[0] for v in rs] for k, rs in sorted(fb)]).reshape(10, 6, 3, 7)
rng = np.random.default_rng(731)
u = rng.multinomial(10, [0.1] * 10, 100000) / 10
w = rng.multinomial(6, [1 / 6] * 6, 100000) / 6
z = np.einsum("bs,sij,bi->bj", u, x.mean(2), w, optimize=True) * 100
print("fallback contrasts")
for l, r in [(3, 2), (3, 0), (3, 1), (4, 3), (6, 3)]:
    print(
        l,
        r,
        (x[..., l] - x[..., r]).mean() * 100,
        np.percentile(z[:, l] - z[:, r], [2.5, 97.5]),
    )
ref = read(D / "fixture/linux_cpu.json")
runtime = [
    [
        "runtime",
        "seed",
        "passes",
        "first_action_max_diff",
        "changed_success",
        "changed_length",
    ]
]
for name in ["linux_cpu", "windows_cpu", "windows_gpu", "linux_gpu"]:
    r = read(D / f"fixture/{name}.json")
    assert set(r) == set(ref) == {"101", "202", "303"}
    for seed in r:
        a, b, c = [np.array(u) - np.array(v) for u, v in zip(r[seed], ref[seed])]
        assert len(b) == len(c) == 128
        runtime.append(
            [
                name,
                seed,
                int(sum(r[seed][1])),
                np.max(abs(a)),
                np.count_nonzero(b),
                np.count_nonzero(c),
            ]
        )
write("runtime.csv", runtime)

boundary = read(D / "../../geometry/boundary.json")
assert len({tuple(k) for k, rs in boundary}) == len(boundary) == 360
y = np.array([[r[0] for r in rs] for k, rs in sorted(boundary)]).reshape(10, 6, 6, 4)
print("boundary", y.sum((0, 1, 2)), y.sum((0, 1)))
v = np.einsum("bs,sij,bi->bj", u, y.mean(2), w, optimize=True) * 100
for l, r in [(1, 0), (3, 2), (3, 1)]:
    print(
        l,
        r,
        (y[..., l] - y[..., r]).mean() * 100,
        np.percentile(v[:, l] - v[:, r], [2.5, 97.5]),
    )
write(
    "boundary.csv",
    [["rolling_mm", "fixed", "exact", "nominal_wait", "prior_wait"]]
    + [
        [rho, *line]
        for rho, line in zip([2.8, 2.9, 2.95, 3.05, 3.10, 3.2], y.sum((0, 1)))
    ],
)
