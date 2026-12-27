"""Estimate a regularized affine fixture law using successful reference trials only."""

import numpy as np

from cg import TRAIN, read, write
from nx_control import OUT
from nx_eval import arm, evaluate


def fit():
    table = read(OUT / "validation.json")
    result = {}
    for j in range(5):
        x, y, w = [], [], []
        for d in TRAIN:
            for _, v, rows in table[f"{d}_{j}"]:
                n = sum(r["ok"] for r in rows)
                if n >= 3:
                    x.append([1, d - 28])
                    y.append(v)
                    w.append((n / 6) ** 4)
        x = np.array(x)
        a = x.T * w
        coef = np.linalg.solve(a @ x + np.diag([0, 3]), a @ y)
        for d in range(25, 32):
            result[f"{d}_{j}"] = ([1, d - 28] @ coef).tolist()
    write(OUT / "pooled.json", result)


if __name__ == "__main__":
    fit()
    evaluate(
        "pool",
        [25, 27, 29, 31],
        [arm(str(s), s, kind="pool", hint="match") for s in [0, 11, 22, 33, 44, 55]],
        10,
        3100000,
    )
