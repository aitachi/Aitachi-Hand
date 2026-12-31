"""Analytical precision policy. Run from decision; no model fitting."""

import torch as t, numpy as np, math, csv
from scipy.stats import t as student
from pathlib import Path

root = Path(__file__).parent
t.set_default_dtype(t.float64)
g = 0.97


def expected(v, d):
    mu = v * 0.75**d
    if not d:
        return (0.07 + 0.26 * v.abs()) ** 2
    var = 0.19**2 * (1 - 0.75 ** (2 * d)) / (1 - 0.75**2)
    absolute = math.sqrt(2 * var / math.pi) * t.exp(-(mu**2) / (2 * var)) + mu * t.erf(
        mu / math.sqrt(2 * var)
    )
    return 0.07**2 + 2 * 0.07 * 0.26 * absolute + 0.26**2 * (var + mu**2)


def value(v, d, j, forecast):
    r = g * 0.84**2
    terms = max(0, 12 - d - j)
    return (
        0.96 * g**d * expected(v, d if forecast else 0) * (1 - r**terms) / (1 - r)
        - 0.04
    )


def simulate(e, d, clip):
    x = e[:, 0, :, 0, None].erf()
    v = e[:, 0, :, 1].erf()
    actions = []
    total = 0
    gain = 0
    payments = 0
    for j in range(12):
        score = value(v, d, j, True)
        current = value(v, d, j, False)
        on = t.ones_like(v, dtype=t.bool)
        buy = t.stack(
            [
                score > 0,
                current > 0,
                on & (j + d < 12),
                (0.96 * expected(v, 0) > 0.04) & (j + d < 12),
                ~on,
                on,
            ],
            2,
        ).double()
        actions.append(buy)
        read = actions[j - d] if j >= d else t.zeros_like(buy)
        x = (
            0.84 * x
            + (0.07 + 0.26 * v.abs())[:, :, None]
            * (1 - 0.8 * read)
            * e[:, j, :, 2, None]
        )
        total = total - g**j * (x.square() + 0.04 * buy)
        payments = payments + g**j * 0.04 * buy
        gain = gain + g**j * buy * score[:, :, None]
        v = 0.75 * v + 0.19 * e[:, j, :, 3]
        if clip:
            x, v = x.clip(-1.5, 1.5), v.clip(-1.5, 1.5)
    count = t.stack(actions).sum(0)
    assert (
        (count[:, :, :4] <= 12 - d).all()
        and (count[:, :, 4] == 0).all()
        and (count[:, :, 5] == 12).all()
    )
    if not d:
        assert t.equal(total[:, :, 0], total[:, :, 1])
    assert t.allclose(
        total[:, :, 2] - total[:, :, 5], payments[:, :, 5] - payments[:, :, 2]
    )
    return (
        t.stack(
            [
                total.mean(1),
                count.mean(1),
                total.topk(205, dim=1, largest=False).values.mean(1),
                gain.mean(1),
            ],
            2,
        )
        .cpu()
        .numpy()
    )


def save(name, header, data):
    with (root / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(data)


if __name__ == "__main__":
    e = t.stack(
        [
            t.randn(
                (12, 2048, 4),
                generator=t.Generator(device="cuda").manual_seed(76100000 + i),
                device="cuda",
            )
            for i in range(128)
        ]
    )
    names = ["forecast", "current", "deadline", "myopic", "never", "always"]
    raw = []
    summary = []
    tests = []
    for clip in [True, False]:
        for d in [0, 1, 3, 6]:
            res = simulate(e, d, clip)
            for a, name in enumerate(names):
                x = res[:, a, :]
                for i, row in enumerate(x):
                    raw.append([clip, d, 76100000 + i, name, *row])
                err = x[:, 0] - res[:, 4, 0] - x[:, 3]
                summary.append(
                    [
                        clip,
                        d,
                        name,
                        *x.mean(0),
                        err.mean(),
                        err.std(ddof=1) / np.sqrt(128),
                    ]
                )
                if clip and d and a in [1, 2, 3]:
                    delta = res[:, 0, 0] - x[:, 0]
                    radius = (
                        student.ppf(1 - 0.05 / 18, 127)
                        * delta.std(ddof=1)
                        / np.sqrt(128)
                    )
                    tests.append(
                        [
                            d,
                            name,
                            delta.mean(),
                            delta.mean() - radius,
                            delta.mean() + radius,
                            (delta > 0).sum(),
                            (res[:, 0, 1] - x[:, 1]).mean(),
                            (res[:, 0, 2] - x[:, 2]).mean(),
                        ]
                    )
    save("lag_blocks.csv", "clipped lag seed rule net orders tail predicted", raw)
    save(
        "lag_summary.csv",
        "clipped lag rule net orders tail predicted error se",
        summary,
    )
    save("lag_tests.csv", "lag ref diff low high wins order_delta tail_delta", tests)
    for r in tests:
        print(r[:2], np.round(r[2:], 6))
    print(
        "max abs standardized residual in unclipped means",
        max(abs(r[-2] / r[-1]) for r in summary if not r[0] and r[-1] > 0),
    )
