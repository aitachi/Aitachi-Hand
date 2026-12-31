from stats1 import *

names = ["time", "state", "early", "cheap", "sac"]
tasks = ["pendulum", "cart"]
rows = [["task", "contrast", "net", "lo", "hi", "wins", "tail", "fees"]]
cells = [["task", "regime", "arm", "net", "tail", "fee", "high_choice"]]
pairs = [["task", "draw", "arm", "net", "tail", "fee", "choice"]]
for k, task in enumerate(tasks):
    z = np.load("r5/" + task + ".npz")["data"].astype(float)
    y = z.reshape(5, 5, 2, 30, 3)
    pick = (y[0, ..., 0] + 0.1 * y[0, ..., 1]).argmax(1)
    x = y[1:, np.arange(5)[:, None], pick, np.arange(30), :]
    a = x[:3].mean(0)
    print(task, pick.sum(1), np.round(a.mean(1), 4))
    for i, j in [(1, 0), (1, 2), (1, 3), (1, 4), (0, 2 + k)]:
        d = a[i] - a[j]
        row = [task, names[i] + " vs " + names[j], *ci(d[:, 0], 10), *d.mean(0)[1:]]
        rows.append(row)
        print(row[1], np.round(row[2:], 5))
    for i, n in enumerate(names):
        for j, label in enumerate(["nominal", "expensive", "fast", "triple", "mean"]):
            cells.append(
                [task, label, n, *(x[j, i] if j < 4 else a[i]).mean(0), pick[i].sum()]
            )
        for j, b in enumerate(a[i]):
            pairs.append([task, j, n, *b, pick[i, j]])
for f, r in zip(["cells", "pairs", "tests"], [cells, pairs, rows]):
    save("r5/" + f + ".csv", r)
