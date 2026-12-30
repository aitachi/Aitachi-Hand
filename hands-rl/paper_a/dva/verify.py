"""Audit time order, test-label blindness, fold sizes and fallback equivalence."""

from external import *
from factor import actions
from domain import data
import domain

domain.M = domain.M.cpu()
for name in ["base", "dva"]:
    for task in ["walker", "hopper", "ant"]:
        for alg in ["ppo", "td3", "sac"]:
            for i in range(3):
                p = (
                    root / "deep" if name == "base" else Path("runs")
                ) / f"{task}_{alg}_{38100 + i}.npz"
                z = np.load(p)
                assert z["steps"] == (600064 if alg == "ppo" else 600000)
                a = z["cases"]
                for k in [1, 3]:
                    m = a[:, k, 1] <= 16
                    assert np.allclose(a[m, k, :2], a[m, k + 1, :2])
                if name == "dva":
                    assert z["trace"].shape == (18, 3) and np.isfinite(z["trace"]).all()
                    assert z["loss_calls"] == (7032 if alg == "ppo" else 74488)
                    w = np.load(p.with_name(p.stem + "_weights.npz"))
                    assert all(np.isfinite(v).all() for v in w.values())
for j in range(3):
    k = 45000000 + j * 16
    z = [
        data(k, range(4), 128),
        data(k + 4, [4, 5], 128),
        data(k + 8, [4, 5], 128),
        data(k + 12, [6, 7, 8], 128, True),
    ]
    x, h, y, s, d, id, event, l = z[-1]
    assert t.equal(h[d > 0, 0], h[d > 0, 1])
    assert t.equal(y[d == 1, ::2], y[d == 1, 1::2])
    fake = (
        x,
        h,
        1 - y,
        1 - s,
        d,
        id + 1,
        event + 1,
        t.cat([l[:, :1], 1 - l[:, 1:]], 1),
    )

    def decision(target):
        a, b = enrich(z[:-1] + [target])
        for u in range(4):
            yield panel(
                *[[sub(v, v[4] == u / 3) for v in group] for group in [a, b]], cfg, True
            )

    for (q, yes), (q2, yes2) in zip(decision(z[-1]), decision(fake)):
        assert t.equal(q, q2) and t.equal(yes, yes2)
        assert t.equal(q[:, 1:16:2], t.where(yes, q[:, :16:2], q[:, 16:]))
print(
    "PASS all 54 motor records, termination and billing, 12 delay panels x 16 masks blind to test labels"
)
