from stats1 import *


def select(z):
    assert z.shape[1:4] == (2, 8, 20)
    assert np.allclose(z[:, 1].reshape(len(z), 4, 2, 20, 3), z[:, 1, :2][:, None])
    y = np.concatenate((z[:, 0], z[:, 1, :2]), 1).reshape(len(z), 5, 2, 20, 3)
    assert np.isfinite(y).all()
    pick = (y[0, ..., 0] + 0.1 * y[0, ..., 1]).argmax(1)
    return y[1:, np.arange(5)[:, None], pick, np.arange(20), :], pick


def report(folder, names, tasks, algs, comp):
    tests = [["algorithm", "contrast", "net", "lo", "hi", "wins", "tail", "fee"]]
    cells = [["algorithm", "task", "method", "net", "tail", "fee", "high_choice"]]
    pairs = [["algorithm", "draw", "method", "net", "tail", "fee", "choice"]]
    for alg in algs:
        x, pick = select(np.load(f"{folder}/{alg}.npy").astype(float))
        a = x.mean(0)
        for i, j in comp:
            diff = a[i] - a[j]
            tests.append(
                [
                    alg,
                    names[i] + " vs " + names[j],
                    *ci(diff[:, 0], len(comp) * len(algs)),
                    *diff.mean(0)[1:],
                ]
            )
        for i, name in enumerate(names):
            for k, y in zip(tasks + ["mean"], list(x) + [a]):
                cells.append([alg, k, name, *y[i].mean(0), pick[i].sum()])
            for j, b in enumerate(a[i]):
                pairs.append([alg, j, name, *b, pick[i, j]])
    for name, y in zip(["tests", "cells", "pairs"], [tests, cells, pairs]):
        save(f"{folder}/{name}.csv", y)
    for row in tests[1:]:
        print(*row[:2], np.round(row[2:], 5))


if __name__ == "__main__":
    report(
        "r2",
        ["plain", "actor", "fee", "both", "rule"],
        ["source", "shock", "degraded", "reverse", "lag1", "inertia", "inventory"],
        ["sac", "td3"],
        [(2, 0), (3, 1), (3, 4)],
    )
