"""Exploratory frozen-policy extension: family-wise protection for cost AND success."""

import numpy as np
from scipy.stats import beta

from results import NAMES, R, ci, write


def simulate_counts():
    import torch as t

    from agent import act, load
    from delay import simulate
    from evaluation import locked, motors

    t.set_default_device("cuda")
    lib = motors()
    model, c = load(locked())
    counts = np.zeros((4, 2, 48, 10, 5), dtype=np.int64)
    for di, delay in enumerate([0, 4, 8, 12]):
        for shock in [0, 1]:
            for k in range(48):
                seed = 900000 + di * 10000 + shock * 1000 + k
                t.manual_seed(seed)
                pick = t.randint(0, len(lib[0]), (65536,))
                d = simulate(
                    tuple(x[pick] for x in lib), 1, seed + 100, 0.14 * shock, delay
                )
                a = act(model, d, c)
                if delay == 12:
                    a = a // 2 * 2
                delta = d["ok"].gather(1, a[:, None]).flatten() - d["ok"][:, 2]
                mask = d["method"] * 2 + d["hit"].long()
                u = t.stack(
                    [t.ones_like(a), delta < 0, delta > 0, a == 3, a == 0], 1
                ).long()
                counts[di, shock, k] = (
                    t.zeros((10, 5), dtype=t.long).index_add_(0, mask, u).cpu().numpy()
                )
            print(delay, shock, flush=True)
    np.save(R / "robust_counts.npy", counts)


def summarize():
    data = np.load(R / "robust_counts.npy")
    assert data.shape == (4, 2, 48, 10, 5) and np.all(
        data[:, :, :, :, 0].sum(3) == 65536
    )
    alpha = 0.05 / (4 * 2 * 10 * 4)

    def upper(n, h):
        return beta.ppf(1 - alpha, h + 1, n - h) if h < n else 1.0

    def lower(n, h):
        return beta.ppf(alpha, h, n - h + 1) if h > 0 else 0.0

    records = []
    results = []
    for i, delay in enumerate([0, 4, 8, 12]):
        allow = np.ones(10, bool)
        for shock in [0, 1]:
            for j, (n, h, r, b, z) in enumerate(data[i, shock].sum(0)):
                safety = lower(n, r) - upper(n, h)
                saving = lower(n, z) - upper(n, b)
                allow[j] &= safety >= 0 and saving > 0
                records.append(
                    {
                        "delay": delay,
                        "shock": shock,
                        "group": NAMES[j // 2],
                        "contact": j % 2,
                        "n": n,
                        "loss": h,
                        "rescue": r,
                        "both": b,
                        "none": z,
                        "success_floor": safety,
                        "saving_floor": saving,
                    }
                )
        for row in records[-20:]:
            row["pass_both"] = int(
                allow[2 * NAMES.index(row["group"]) + row["contact"]]
            )
        for shock in [0, 1]:
            d = dict(np.load(R / f"lag{shock}_{delay}.npz"))
            active = allow[2 * d["method"] + d["hit"].astype(int)]
            a = np.where(active, d["candidate"], 2)
            idx = np.arange(len(a))
            s = d["ok"][idx, a] - d["ok"][:, 2]
            saved = 1 - np.array([0, 1, 1, 2])[a]
            g = d["y"][idx, a].astype(float) - d["y"][:, 2] + 0.01 * saved
            for key, m in [
                ("all", idx >= 0),
                *[(k, d["method"] == j) for j, k in enumerate(NAMES)],
            ]:
                row = {
                    "delay": delay,
                    "shock": shock,
                    "group": key,
                    "passed": allow.sum(),
                    "active": active[m].mean(),
                }
                for metric, v in [("success", s), ("saving", saved), ("gain", g)]:
                    row[metric], row[metric + "_lo"], row[metric + "_hi"] = ci(
                        v[m].astype(float).reshape(24, -1).mean(1)
                    )
                results.append(row)
                if key == "all":
                    print(
                        delay,
                        shock,
                        allow.sum(),
                        *[
                            round(row[k] * 100, 3)
                            for k in ["active", "success", "saving", "gain"]
                        ],
                    )
    write("joint_bounds.csv", records)
    write("joint_test.csv", results)


if __name__ == "__main__":
    import sys

    if "simulate" in sys.argv:
        simulate_counts()
    summarize()
