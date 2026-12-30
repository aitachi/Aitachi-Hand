import torch as t, numpy as np, csv, itertools
from phaseworld import simulate

t.set_default_device("cuda")
w = t.tensor(np.load("../substitute/runs/confirm0.npz")["adaptive_w"])
bank = t.arange(6, 9).repeat(3), t.arange(3).repeat_interleave(3), w
rows = []
for j, (m, r, v, d) in enumerate(
    itertools.product(
        [0.75, 1, 1.25, 2], [1 / 3, 1, 2, 4], [0, 0.005, 0.02], [0, 4, 8, 12]
    )
):
    z = simulate(bank, 512, 8050000 + d, 0.14, d, False, m, r, v)
    Y = z["y"]
    S = z["ok"]
    for f in [0, 1]:
        for price in [0.002, 0.01, 0.05]:
            # static best from an independent selection half, reported on test half
            a = Y[:, [f, 2 + f, 4 + f, 6 + f]] - price * t.tensor([0, 1, 1, 2])
            train = a.reshape(9, 512, 4)[:, :256].reshape(-1, 4)
            test = a.reshape(9, 512, 4)[:, 256:].reshape(-1, 4)
            k = int(train.mean(0).argmax())
            mean = test.mean(0)
            ok = (
                S[:, [f, 2 + f, 4 + f, 6 + f]]
                .reshape(9, 512, 4)[:, 256:]
                .reshape(-1, 4)
            )
            rows.append(
                [
                    m,
                    r,
                    v,
                    d,
                    f,
                    price,
                    k,
                    *mean.tolist(),
                    float(mean[k] - mean[2]),
                    float(ok[:, k].mean() - ok[:, 2].mean()),
                    float(test.max(1).values.mean() - mean[k]),
                ]
            )
with open("phase.csv", "w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        "mass ratio velocity_noise delay blend price chosen skip late early both net_vs_early success_vs_early hindsight_gap".split()
    )
    writer.writerows(rows)
