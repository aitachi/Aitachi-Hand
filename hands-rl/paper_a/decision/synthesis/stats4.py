from stats1 import *

names = ["plain", "full", "sham", "cost", "early", "cheap"]
tasks = ["pendulum", "cart"]
rows = [["task", "reference", "net", "lo", "hi", "wins", "tail", "fees"]]
cells = [["task", "regime", "arm", "net", "tail", "fee", "high_choice"]]
pairs = [["task", "draw", "arm", "net", "tail", "fee", "choice"]]
for task in tasks:
    z = np.load("r4/" + task + ".npy").astype(float)
    assert z.shape == (4, 3, 8, 30, 3)
    assert np.allclose(z[:, 1:].reshape(4, 2, 4, 2, 30, 3), z[:, 1:, :2][:, :, None])
    y = np.concatenate((z[:, 0], z[:, 1, :2], z[:, 2, :2]), 1).reshape(4, 6, 2, 30, 3)
    pick = (y[0, ..., 0] + 0.1 * y[0, ..., 1]).argmax(1)
    x = y[1:, np.arange(6)[:, None], pick, np.arange(30), :]
    a = x.mean(0)
    print(task, pick.sum(1), np.round(a.mean(1), 4))
    for i, n in enumerate(names):
        if i != 1:
            d = a[1] - a[i]
            row = [task, n, *ci(d[:, 0], 10), *d.mean(0)[1:]]
            rows.append(row)
            print(n, np.round(row[2:], 5))
        for j, k in enumerate(["nominal", "expensive", "fast", "mean"]):
            cells.append(
                [task, k, n, *(x[j, i] if j < 3 else a[i]).mean(0), pick[i].sum()]
            )
        for j, b in enumerate(a[i]):
            pairs.append([task, j, n, *b, pick[i, j]])
for f, r in zip(["cells", "pairs", "tests"], [cells, pairs, rows]):
    save("r4/" + f + ".csv", r)
