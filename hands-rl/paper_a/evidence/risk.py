import torch as t, numpy as np, csv
from phaseworld import simulate
from scipy.special import rel_entr


def endpoint(x, upper):
    a = x if upper else np.zeros_like(x)
    b = np.ones_like(x) if upper else x
    for j in range(65):
        p = (a + b) / 2
        small = n * (rel_entr(x, p) + rel_entr(1 - x, 1 - p)) < np.log(9 * 20 / 0.05)
        a, b = np.where(small == upper, p, a), np.where(small == upper, b, p)
    return b if upper else a


t.set_default_device("cuda")
w = t.tensor(np.load("../substitute/runs/confirm0.npz")["adaptive_w"])
bank = t.arange(6, 9).repeat(3), t.arange(3).repeat_interleave(3), w
n = 9 * 16384
rows = []
for i, (name, m, r, dam) in enumerate(
    [
        ("normal", 1, 1 / 3, 1),
        ("mass", 1.25, 1 / 3, 1),
        ("noise", 1, 2, 1),
        ("damping", 1, 1 / 3, 0.65),
        ("joint", 1.25, 2, 0.65),
    ]
):
    for d in [0, 4, 8, 12]:

        def sample(k, size):
            z = simulate(
                bank,
                size,
                9150000 + 100 * i + 5 * d + k,
                0.14,
                d,
                False,
                m,
                r,
                0.0,
                dam,
            )
            x = z["f0"]
            x = t.cat([x, x.square(), t.ones_like(x[:, :1])], 1)
            return x, z["y"], z["ok"]

        x, y, s = sample(0, 1024)
        target = y[:, 1] - y[:, 5] + 0.01 + 0.2 * (s[:, 1] - s[:, 5])
        beta = t.linalg.solve(x.T @ x + t.eye(x.size(1)), x.T @ target)
        x, y, s = sample(1, 1024)
        grid = t.tensor([0.0, 0.003, 0.006, 0.009, 0.012, 0.02, 0.03])
        q = (x @ beta)[:, None] > grid
        chosen = grid[
            (
                (
                    q * (y[:, 1] - y[:, 5] + 0.01 + 0.2 * (s[:, 1] - s[:, 5]))[:, None]
                ).mean(0)
            ).argmax()
        ]

        def panel(k, size):
            x, y, s = sample(k, size)
            skip = (x @ beta) > chosen
            dy = skip * (y[:, 1] - y[:, 5])
            ds = skip * (s[:, 1] - s[:, 5])
            net = dy + 0.01 * skip
            z = t.stack(
                [
                    ds.relu(),
                    (-ds).relu(),
                    skip,
                    net.relu() / 1.01,
                    (-net).relu(),
                    *((-dy - v).relu() / (1 - v) for v in [0, 0.02, 0.05, 0.1]),
                ]
            )
            return (
                z.double().mean(1).cpu().numpy(),
                float((1 - s[:, 5] - ds).mean()),
                float((1 - s[:, 4]).mean()),
                float((1 - s[:, 5]).mean()),
            )

        a = panel(2, 16384)[0]
        b, fail, plain, ref = panel(3, 4096)
        l = endpoint(a, False)
        u = endpoint(a, True)
        risk = min(v + (1 - v) * q / 0.02 for v, q in zip([0, 0.02, 0.05, 0.1], u[5:]))
        rows.append(
            [
                name,
                d,
                float(chosen),
                l[0] - u[1],
                u[1],
                l[2],
                1.01 * l[3] - u[4],
                risk,
                b[0] - b[1],
                b[1],
                b[2],
                1.01 * b[3] - b[4],
                fail,
                plain,
                ref,
            ]
        )
with open("risk.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "condition delay threshold lower_success upper_harm lower_saving lower_net upper_tail success harm saving net failure plain_failure early_failure".split()
    )
    w.writerows(rows)
