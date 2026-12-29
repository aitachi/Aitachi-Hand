"""External reset and rolling grid. Frozen allocation with matched purchase budgets."""

import csv
from math import erf

import numpy as np
from audit_cal133 import tables
from audit_transfer131 import D, load, mix, profiles

raw = load("paired136", profiles, 5, 8)[..., 1:].reshape(3, 4, 5, 2, 4, 3, 4)
rho = np.array([2.1, 2.3, 2.7, 2.9])
rng = np.random.default_rng(136)
c = rng.multinomial(3, [1 / 3] * 3, 30000) / 3
w = rng.multinomial(5, [0.2] * 5, (30000, 3)) / 5
s = rng.multinomial(4, [0.25] * 4, 30000) / 4


def ci(x):
    # batch, diameter, shape, start, rolling length, policy
    y = x.mean((2, 4))
    t = np.einsum("bdip,nb,ndi,np->n", y, c, w, s, optimize=True) / 3
    return np.round([100 * x.mean(), *np.percentile(t * 100, [2.5, 97.5])], 5)


def masses(sd):
    if sd == 0:
        return np.eye(3)[[0, 1, 1, 2]]

    def cdf(v):
        return 0.5 * (1 + erf(v / (sd * np.sqrt(2))))

    return np.array([np.diff([0, cdf(2.25 - r), cdf(2.75 - r), 1]) for r in rho])


def branch(table, sd, late):
    avg = table.sum(2)
    score = table.max(-1).sum(-1) - avg.max(-1)
    buy = np.isin(np.arange(6), np.argsort(-score.ravel(), kind="stable")[:3]).reshape(
        3, 2
    )
    flag = buy[:, [0, 1, 0, 1], None, None, None, None]
    assert flag.mean() == 0.5
    prior = mix(avg)[:, [0, 1, 0, 1]]
    lookup = mix(table)[:, [0, 1, 0, 1]]
    b = np.einsum("dka,dkimrap->dkimrp", prior, raw)
    v = np.einsum("rf,dkfa,dkimrap->dkimrp", masses(sd), lookup, raw)
    delta = (v - b) * (1 - late)
    return np.array([b, b + delta, b + 0.5 * delta, b + flag * delta])


rows = [
    [
        "sd_mm",
        "late_fraction",
        "mu",
        "prior_pct",
        "all_pct",
        "random_pct",
        "target_pct",
        "vs_prior_pp",
        "lo",
        "hi",
        "vs_random_pp",
        "random_lo",
        "random_hi",
        "net_pp_cost_0.01",
    ]
]
contrasts = [["sd_mm", "late_fraction", "comparison", "interaction_pp", "lo", "hi"]]
splits = [["fit", "mu", "shape", "target_vs_prior_pp", "target_vs_random_pp"]]
for sd, late in ((0, 0), (0.10, 0), (0.25, 0), (0.25, 0.25), (0.5, 0)):
    batch = np.array([branch(tables[k], sd, late) for k in (133, 134, 135)])
    assert np.allclose(batch[:, 2], (batch[:, 1] + batch[:, 0]) / 2)
    for j, mu in enumerate((1.1, 1.2)):
        b, v, r, t = np.moveaxis(batch[:, :, :, :, :, j], 1, 0)
        rows.append(
            [
                sd,
                late,
                mu,
                *[100 * a.mean() for a in (b, v, r, t)],
                *ci(t - b),
                *ci(t - r),
                100 * (t - b).mean() - 0.5,
            ]
        )
        if not sd:
            for k, tag in enumerate((133, 134, 135)):
                for h, name in enumerate(profiles):
                    splits.append(
                        [
                            tag,
                            mu,
                            name,
                            100 * (t - b)[k, :, h].mean(),
                            100 * (t - r)[k, :, h].mean(),
                        ]
                    )
    for idx, label in ((0, "prior"), (2, "random")):
        diff = batch[:, 3] - batch[:, idx]
        contrasts.append(
            [sd, late, label, *ci(diff[:, :, :, :, 1] - diff[:, :, :, :, 0])]
        )
for tag, records in (
    ("paired136", rows),
    ("strata136", splits),
    ("contrast136", contrasts),
):
    with (D / (tag + ".csv")).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(records)
