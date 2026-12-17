import numpy as np

from finger_turn import build, cycle, probe_strokes, track


def optimize():
    m, t, a = build()
    rng = np.random.default_rng(1701)
    mu = np.array([-0.09, 0.48, 0.36, 1.1, 1.035, 0, 0])
    sd = np.array([0.09, 0.13, 0.12, 0.035, 0.04, 0.035, 0.035])
    best = -1e5
    for j in range(9):
        results = []
        for x in rng.normal(mu, sd, (28, 7)):
            p = track(
                cycle(m, t, press=x[:3] / 1000, gain=[1, *x[3:5]], offset=[0, *x[5:]])
            )
            if (p < m.jnt_range[:10, 0]).any() or (p > m.jnt_range[:10, 1]).any():
                continue
            v = probe_strokes(m, t, a, p, 2)
            loads = v[:, 2:5]
            w = (v[:, 1, None] * v[:, 5:8]).sum(0)
            together = (loads.min(1) > 0.05).mean()
            score = (
                w.min() + 2 * together - 0.12 * max(0, loads.max() - 5) + v[-1, 0] * 0.4
            )
            results.append((score, x))
            if score > best:
                best = score
                print(
                    j,
                    round(best, 3),
                    x.round(5),
                    w.round(2),
                    round(together, 2),
                    loads.max(0).round(1),
                    v[-1, 0],
                    flush=True,
                )
        elite = np.array([x for _, x in sorted(results, reverse=True)[:7]])
        mu = elite.mean(0)
        sd = np.maximum(elite.std(0), 0.08 * sd)


if __name__ == "__main__":
    optimize()
