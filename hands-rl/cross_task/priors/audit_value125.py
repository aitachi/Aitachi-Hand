"""Fit a prefix-only value predictor and evaluate on new resets, policies and materials."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
_, (mu, sd, beta), _ = json.loads((G / "identify.json").read_text())


def panel(name, seeds, diameters, positions, mats):
    records = sorted(json.loads((G / (name + ".json")).read_text()))
    assert [k for k, *_ in records] == [
        [s, d, k, i, j]
        for s in seeds
        for d in diameters
        for k in (
            ("fillet65", "oval", "round")
            if name == "shape126"
            else ("fillet90", "mild", "round")
        )
        for i in range(positions)
        for j in range(mats)
    ]
    features = []
    for k, x, e, v in records:
        assert all(z[0] in (0, 1) for z in v)
        if e is None:
            assert v[0] == v[1] and v[0][1] <= 4
            features.append(np.zeros(41))
        else:
            assert v[0][1] > 4 and np.shape(x) == (4, 10)
            assert (
                abs(np.clip(np.r_[1.0, (np.ravel(x) - mu) / sd] @ beta, 2.0, 3.2) - e)
                < 1e-10
            )
            features.append(np.r_[np.ravel(x), e])
    y = np.array([v[:2] for k, x, e, v in records])[..., 0]
    live = np.array([e is not None for k, x, e, v in records])
    return np.array(features), live, y[:, 0], y[:, 1] - y[:, 0]


x, ok, h, g = panel("middle124", (44, 66, 88, 110), (27, 28, 29), 6, 4)
mean = x[ok].mean(0)
std = x[ok].std(0).clip(0.00001)


def design(a):
    z = np.clip((a - mean) / std, -4.0, 4.0)
    return np.column_stack((np.ones(len(z)), z, z * z))


A = design(x[ok])
coef = np.linalg.solve(A.T @ A + np.diag([0.0] + [100.0] * 82), A.T @ g[ok])
print("fit", ok.sum(), "discordance", np.count_nonzero(g))


def test(tag, seeds):
    print(tag)
    n = len(seeds)
    x, ok, h, g = panel(tag, seeds, (26, 28, 30), 8, 6)
    # A retrospective bound for this specific pair of actions, never a policy input.
    profiles = sorted(
        {row[0][2] for row in json.loads((G / (tag + ".json")).read_text())}
    )
    with (D / (tag + "_bound.csv")).open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["profile", "pairs", "eligible", "hold", "read", "best_of_two"])
        for i, profile in enumerate(profiles):
            mask = np.indices((n, 3, 3, 8, 6))[2].ravel() == i
            out.writerow(
                [
                    profile,
                    mask.sum(),
                    *(a[mask].sum() for a in [ok, h, h + g, h + np.maximum(g, 0)]),
                ]
            )
    scores = design(x) @ coef
    rng = np.random.default_rng(125)
    w = rng.multinomial(8, [1 / 8] * 8, (50000, 3)) / 8
    s = rng.multinomial(n, [1 / n] * n, 50000) / n

    def shape(a):
        return a.reshape(n, 3, 3, 8, 2, 3)

    def boot(a):
        z = shape(a).mean((2, 4, 5))
        return np.r_[z.mean(), np.einsum("ns,sdi,ndi->n", s, z, w, optimize=True) / 3]

    def interval(a):
        return [100 * a[0], *np.percentile(a[1:] * 100, [2.5, 97.5])]

    live = boot(ok)
    gain = boot(g)
    rows = [
        [
            "mode",
            "reads",
            "passes",
            "wins",
            "losses",
            "pp",
            "lo",
            "hi",
            "net",
            "net_lo",
            "net_hi",
            "matched",
            "matched_lo",
            "matched_hi",
            "within_diameter_shape_pp",
        ]
    ]
    for name, buy in [
        ("hold", np.zeros_like(ok)),
        ("read", ok),
        ("mismatch", ok & (x[:, -1] < 2.5)),
        ("value", ok & (scores > 0.01)),
    ]:
        z = g * buy
        a = boot(z)
        rate = boot(buy)
        groupgain, groupbuy, groupok = [
            shape(arr).sum((0, 3, 4, 5)) for arr in (g, buy, ok)
        ]
        r = [
            name,
            buy.sum(),
            h.sum() + z.sum(),
            (z > 0).sum(),
            (z < 0).sum(),
            *interval(a),
            *interval(a - 0.01 * rate),
            *interval(a - gain * rate / live),
            100
            * (
                z.mean()
                - np.sum(groupgain * groupbuy / np.maximum(1, groupok)) / len(z)
            ),
        ]
        print(
            name,
            np.round(r[1:], 3),
            "hits by size",
            shape(h + z).sum((0, 2, 3, 4, 5)),
            "mu",
            shape(h + z).sum((0, 1, 2, 3, 5)),
        )
        print("hits by profile", shape(h + z).sum((0, 1, 3, 4, 5)))
        rows.append(r)
    with (D / f"{tag}.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


test("value125", (11, 22, 55, 99))
test("shape126", (55, 77, 99))
