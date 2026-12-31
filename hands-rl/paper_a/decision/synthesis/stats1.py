import csv, json, numpy as np
from scipy.stats import t
from pathlib import Path


def save(file, rows):
    with open(file, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def ci(x, m):
    n = len(x)
    w = t.ppf(1 - 0.025 / m, n - 1) * np.std(x, ddof=1) / np.sqrt(n)
    return [x.mean(), x.mean() - w, x.mean() + w, int((x > 0).sum())]


if __name__ == "__main__":
    arr = np.array([np.load(f"r1/eval{u}.npy") for u in (4, 12)]).astype(float)
    assert arr.shape == (2, 15, 2, 8, 10, 3) and np.isfinite(arr).all()
    assert np.allclose(arr[0, :, 1], arr[1, :, 1])
    assert np.allclose(arr[:, :, 1], arr[:, :, 1, :1])
    assert np.allclose(
        *[
            json.loads(Path(f"r1/sac{u}.json").read_text())["trace"][0][1]
            for u in [4, 12]
        ]
    )
    y = arr[:, :7, 0].mean(1)
    a, b = y[:, 5] - y[:, 2]
    tests = [["contrast", "diff", "lo", "hi", "positive"]]
    for label, x in zip(
        ["net4", "fee4", "net12", "fee12", "update04", "interaction"],
        [a[:, 0], a[:, 2], b[:, 0], b[:, 2], (y[1, 5] - y[0, 5])[:, 0], (b - a)[:, 0]],
    ):
        tests.append([label, *ci(x, 6)])
    save("r1/tests.csv", tests)
    save(
        "r1/screen.csv",
        [["updates", "alpha", "net", "tail", "fees", "gap_to_rule"]]
        + [
            [u, r, *v, v[0] - arr[j, :7, 1, 0, :, 0].mean()]
            for j, u in enumerate((4, 12))
            for r, v in zip(
                [0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16], y[j].mean(1)
            )
        ],
    )
    print(
        Path("r1/tests.csv").read_text(),
        np.round(y.mean(2)[:, :, [0, 2]], 4),
        arr[0, :7, 1, 0, :, 0].mean(),
    )
