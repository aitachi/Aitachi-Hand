"""No target actor, large shift label, or target outcome may enter a fitted gate."""

import numpy as np
from analyze import bins, choose, compare, evaluate, fit, load


def check(z, y):
    assert np.array_equal(bins(np.array([-0.2, -0.1, 0, 0.10])), [0, 1, 2, 3])
    for t in range(5):
        for arm in range(2, 8):
            q, a, n = fit(z, y, t, arm)
            assert np.isfinite(q).all() and n.sum() == 768
            fake = y.copy()
            fake[:, 3:] = 1 - fake[:, 3:]
            fake[t] = 0
            fake[:, :, :, 64:] = 0
            z2 = z.copy()
            z2[t] = 99
            z2[:, 3:] = 87
            assert all(
                np.array_equal(p, r)
                for p, r in zip((q, a, n), fit(z2, fake, t, arm), strict=True)
            )
            k = choose(q, z[t, 3:], 0.0)
            for price in [0.005, 0.01, 0.02, 0.05]:
                nxt = choose(q, z[t, 3:], price)
                assert not np.any((nxt == 2) & (k != 2))
                k = nxt
    u = np.zeros((5, 10, 128))
    assert compare(u, u)["p_equivalence"] == 0
    assert compare(u + 0.021, u)["p_equivalence"] == 1
    v, k, raw = evaluate(z, y, 0, 2, 0.01)
    assert np.array_equal(v["gate"], raw - 0.01 * (k == 2) - 0.002)
    for t in range(5):
        for j in range(10):
            for i in range(128):
                assert raw[t, j, i] == y[t, j + 3, k[t, j, i], i]
    print(
        "Split isolation, monotone requests, TOST checks and all 6400 PPO routes passed."
    )


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    check(rng.normal(size=(5, 53, 128)), rng.integers(0, 2, size=(5, 53, 13, 128)))
    check(*load())
