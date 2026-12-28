"""Refit on calibration episodes only. Missed deliveries remain charged."""

import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def panel(part):
    rows = sorted(json.loads((D / f"../../geometry/value_{part}.json").read_text()))
    assert len(rows) == len({tuple(r[0]) for r in rows}) == (288, 384)[part]
    for key, prefix, ok, n in rows:
        assert len(prefix) == min(4, n[0])
        assert n[0] > 4 or len(set(ok)) == len(set(n)) == 1
        assert n[0] > 6 or ok[0] == ok[2] == ok[3]
    valid = np.array([r[3][0] > 4 for r in rows])
    data = np.array(
        [np.ravel(r[1]) if v else np.zeros(40) for r, v in zip(rows, valid)]
    )
    return np.array([r[2] for r in rows]), data, valid, rows


y, x, valid, cal = panel(0)
a, b, live, test = panel(1)
for k in [0, 1, 3, 4]:
    assert not {r[0][k] for r in cal} & {r[0][k] for r in test}
mu = x[valid].mean(0)
sd = np.maximum(1e-5, x[valid].std(0))


def design(x):
    return np.column_stack((np.ones(len(x)), (x - mu) / sd))


X = design(x[valid])
Y = np.column_stack(
    (y[:, 1:] - y[:, [0]], [[2.0, 2.4, 2.8, 3.2][r[0][-1]] for r in cal])
)
beta = np.linalg.solve(X.T @ X + np.diag([0.0] + [10.0] * 40), X.T @ Y[valid])
pred = design(b) @ beta
print("eligibility", valid.sum(), live.sum(), "cal", y.sum(0), "test", a.sum(0))
print("hold, exact, delayed, noisy", a.reshape(4, 2, 3, 4, 4, 4).sum((0, 2, 3, 4)))
rng = np.random.default_rng(107)
sw = rng.multinomial(4, [0.25] * 4, 50000) / 4
pw = rng.multinomial(4, [0.25] * 4, (50000, 2)) / 4


def ci(d):
    v = d.reshape(4, 2, 3, 4, 4).mean((2, 4))
    return np.percentile(
        np.einsum("ns,sdi,ndi->n", sw, v, pw, optimize=True) * 50, [2.5, 97.5]
    )


for j in (1, 2, 3):
    delta = a[:, j] - a[:, 0]
    print("arm", j, "benefit/harm", sum(delta > 0), sum(delta < 0))
    for name, buy in [
        ("value", pred[:, j - 1] > 0.01),
        ("mismatch", abs(np.clip(pred[:, 3], 2.0, 3.2) - 3) > 0.25),
    ]:
        take = live & buy
        gain = take * delta
        r = take.sum() / live.sum()
        print(
            name,
            take.sum(),
            int(a[:, 0].sum() + gain.sum()),
            "random",
            round(a[:, 0].sum() + r * delta.sum(), 3),
            "net vs hold pp",
            round((gain - 0.01 * take).mean() * 100, 3),
            ci(gain - 0.01 * take).round(3),
        )
        assert not take[~live].any()
