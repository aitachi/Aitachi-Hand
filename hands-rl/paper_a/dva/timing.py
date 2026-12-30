"""Exploratory timing reversal map under the A157 warning process."""

import csv, torch as t
from domain import simulate, M

bank = (t.arange(6, 9).repeat(3), t.arange(3).repeat_interleave(3), M)
with open("sweep.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "seed",
            "delay",
            "sigma",
            "group",
            "late_minus_early",
            "interaction",
            "late_minus_skip",
            "early_minus_skip",
        ]
    )
    for i in range(30):
        for d in [0, 4, 8, 12]:
            for shock in [0, 0.07, 0.14, 0.21, 0.28, 0.35]:
                z = simulate(
                    bank,
                    1024,
                    44500000 + 16 * i + d,
                    shock,
                    d,
                    False,
                    1.22,
                    2,
                    0.004,
                    0.75,
                )
                a, b, c, e = z["y"][:, 1::2].T
                q = z["forecast"][:, 0]
                y = t.stack([b - c, e - b - c + a, b - a - 0.01, c - a - 0.01], 1) * 100
                for group, mask in [
                    ("all", q >= 0),
                    ("low", q < 0.25),
                    ("high", q > 0.75),
                    ("switch", z["event"] == 18),
                ]:
                    w.writerow([i, d, shock, group, *y[mask].mean(0).tolist()])
        f.flush()
