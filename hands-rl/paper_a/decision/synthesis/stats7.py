from stats1 import *

names = ["time", "state", "finite", "extended"]
rows = [["task", "contrast", "net", "lo", "hi", "wins", "tail", "fees"]]
cells = [["task", "broad", "regime", "arm", "net", "tail", "fee", "high_choice"]]
pairs = [["task", "broad", "draw", "arm", "net", "tail", "fee", "choice"]]
for task in ["pendulum", "cart"]:
    gaps = []
    for b in [0, 1]:
        z = np.load("r7/" + task + str(b) + ".npz")
        y = z["data"].reshape(5, 4, 2, 30, 3).astype(float)
        pick = (y[0, ..., 0] + 0.1 * y[0, ..., 1]).argmax(1)
        x = y[1:, np.arange(4)[:, None], pick, np.arange(30), :]
        a = x[:3].mean(0)
        gaps.append(a[0] - a[3])
        if not b:
            ext = a[3] - a[2]
        print(
            task,
            b,
            "ceiling",
            sum(z["pick"][pick[2], np.arange(30)] % 8 == 7),
            "net",
            np.round(a[:, :, 0].mean(1), 5),
        )
        for i, n in enumerate(names):
            for j, label in enumerate(
                ["nominal", "expensive", "fast", "triple", "mean"]
            ):
                cells.append(
                    [
                        task,
                        b,
                        label,
                        n,
                        *(x[j, i] if j < 4 else a[i]).mean(0),
                        pick[i].sum(),
                    ]
                )
            for j, v in enumerate(a[i]):
                pairs.append([task, b, j, n, *v, pick[i, j]])
    for key, d in zip(
        ["nominal training", "broad training", "extension", "interaction"],
        [gaps[0], gaps[1], ext, gaps[1] - gaps[0]],
    ):
        row = [task, key, *ci(d[:, 0], 8), *d.mean(0)[1:]]
        rows.append(row)
        print(key, np.round(row[2:], 6))
for f, r in zip(["cells", "pairs", "tests"], [cells, pairs, rows]):
    save("r7/" + f + ".csv", r)
