"""Confirm tie sensitivity on fresh starts and policies in the active material stratum."""

import json
from itertools import permutations
from math import erf

import numpy as np
from audit_mount128 import G, cases, mount, save, score_grid, sizes, y


def audit(panel):
    name, start = {129: ("confirm129", 3), 130: ("low130", 0)}[panel]
    fresh = json.loads((G / (name + ".json")).read_text())
    assert [c for c, _ in fresh] == [
        [d, k, i, j]
        for d in sizes
        for k in ("round", "fillet90")
        for i in range(8)
        for j in range(start, start + 3)
    ]
    grid = {}
    end = {}
    for n, ((d, k, i, j), _) in enumerate(cases):
        grid[d, k, j] = score_grid[n][:2]
        end.setdefault((d, k), np.zeros((6, 3)))[j] += y[n].sum(1)

    obs = []
    scores = []
    for (d, k, i, j), arms in fresh:
        assert [p for p, *_ in arms] == [mount[d], 0, 1]
        for _, a, v in arms:
            assert len(v) == 4
            for ok, n, spin, peak, pairs, steps in v:
                assert ok in (0, 1) and np.isfinite([spin, peak]).all()
                assert not ok or (
                    n == 20
                    and steps == 4060
                    and peak < 6
                    and pairs >= 2
                    and 360 <= spin <= 370
                )
        obs.append([[v[0] for v in arm[2]] for arm in arms])
        scores.append(
            [
                grid[d, k, j],
                [end[d, k].sum(0), end[d, k][j]],
                [end[d, k][start : start + 3].sum(0), end[d, k][j]],
            ]
        )
    z = np.array(obs)
    a = np.array(scores)
    rng = np.random.default_rng(panel)
    w = rng.multinomial(8, [0.125] * 8, (30000, 3)) / 8
    s = rng.multinomial(4, [0.25] * 4, 30000) / 4

    def ci(x):
        r = x.reshape(3, 2, 8, 3, 4).mean((1, 3))
        t = np.einsum("din,bdi,bn->b", r, w, s, optimize=True) / 3
        return np.round([100 * x.mean(), *np.percentile(t * 100, [2.5, 97.5])], 4)

    rows = [
        [
            "objective",
            "priority",
            "blind_hits",
            "exact_hits",
            "delta_pp",
            "lo",
            "hi",
            "blind_vs_original",
            "lower",
            "upper",
            "exact_vs_original",
            "low",
            "high",
        ]
    ]
    print("fixed", z.sum((0, 2)))
    for name, b in (
        ("approach", a[:, 0]),
        ("tie_by_endpoint", a[:, 0] * 1000 + a[:, 1]),
        ("endpoint", a[:, 1]),
        ("matched_mu", a[:, 2]),
    ):
        for order in permutations(range(3)):
            idx = np.array(order)[b[:, :, order].argmax(2)]
            v = z[np.arange(len(z))[:, None], idx]
            rows.append(
                [
                    name,
                    "-".join(map(str, order)),
                    *v.sum((0, 2)),
                    *ci(v[:, 1] - v[:, 0]),
                    *ci(v[:, 0] - z[:, 0]),
                    *ci(v[:, 1] - z[:, 0]),
                ]
            )
        ties = b == b.max(2, keepdims=True)
        v = np.einsum("nka,nas->nks", ties / ties.sum(2, keepdims=True), z)
        rows.append(
            [
                name,
                "uniform",
                *v.sum((0, 2)),
                *ci(v[:, 1] - v[:, 0]),
                *ci(v[:, 0] - z[:, 0]),
                *ci(v[:, 1] - z[:, 0]),
            ]
        )
        print(name, rows[-1], v.sum(0))
    save(name + ".csv", rows)

    # Only rolling length varies in this evaluation. Use exact Gaussian bin masses.

    def cdf(t):
        return 0.5 * (1 + erf(t / np.sqrt(2)))

    cost = [
        [
            "sigma_mm",
            "expected_successes",
            "vs_blind_pp",
            "lo",
            "hi",
            "round_delta",
            "fillet90_delta",
        ]
    ]
    for sigma in (0, 0.1, 0.25, 0.5, 1.0):
        weights = []
        for (d, k, i, j), _ in fresh:
            scores = end[d, k][start : start + 3]
            m = scores == scores.max(1, keepdims=True)
            if sigma:
                r = j - start
                prob = np.diff(
                    [0, cdf((0.5 - r) * 0.5 / sigma), cdf((1.5 - r) * 0.5 / sigma), 1]
                )
            else:
                prob = np.eye(3)[j - start]
            weights.append(prob @ (m / m.sum(1, keepdims=True)))
        measured = np.einsum("na,nas->ns", weights, z)
        if not sigma:
            assert np.allclose(measured, v[:, 1])
        delta = measured - v[:, 0]
        cost.append(
            [
                sigma,
                measured.sum(),
                *ci(delta),
                *delta.reshape(3, 2, 8, 3, 4).sum((0, 2, 3, 4)),
            ]
        )
    save(f"noise{panel}.csv", cost)


if __name__ == "__main__":
    audit(129)
    audit(130)
