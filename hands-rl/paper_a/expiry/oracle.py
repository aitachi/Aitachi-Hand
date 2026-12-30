"""Post hoc sensitivity only. Known disturbance scales are an extra calibration input."""

import math, json, csv
import trial as m
import torch as t

cfg = json.load(open("lock.json"))["cfg"]


def recal(batch, shock):
    x, h, *rest = batch
    x, h = x.clone(), h.clone()
    p = x[:, -3]
    valid = lambda sig: math.erf(0.08 / math.sqrt(2 * (0.045**2 + sig**2)))
    x[:, -2] = (1 - p) * valid(0) + p * valid(shock)
    x[:, -1] = p * (1 - x[:, -2])
    h[:, :, -2:] = x[:, None, -2:]
    return x, h, *rest


def evalpair(tr, va, te, mode):
    pairs = [
        m.train(tr, va, te, [deg, 10, tail] + cfg[3:], mode)
        for deg in [1, 2]
        for tail in [0, 2]
    ]
    p, q = [
        t.cat([t.full((len(b[0]), 1), 2), *arr], 1)
        for b, arr in zip((va, te), zip(*pairs))
    ]
    v = m.metrics(va, p)
    picks = []
    for j in range(4):
        z = v[va[4] == j / 3]
        mean = z.mean(0)
        tail = (1 - z[:, :, 4]).topk(int(math.ceil(len(z) * 0.1)), dim=0).values.mean(0)
        good = (mean[:, 1] >= mean[0, 1] - 0.005) & (tail <= tail[0] + 0.005)
        picks.append(mean[:, 0].masked_fill(~good, -100).argmax())
    q = q.gather(1, t.stack(picks)[(te[4] * 3).round().long(), None])
    return m.metrics(te, q)[:, 0, :3].mean(0).tolist()


with open("oracle.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "seed known_scale valid observed brier greedy success_g reads_g joint success_j reads_j".split()
    )
    for i in range(30):
        seed = 28200000 + 12 * i
        tr = m.data(seed, range(4), 1024)
        va = m.data(seed + 4, [4, 5], 1024)
        te = m.data(seed + 8, [6, 7, 8], 2048, True)
        original = m.forecast(tr, (tr, va, te))
        for j in range(2):
            a, b, c = (
                original
                if not j
                else [recal(z, s) for z, s in zip(original, [0.14, 0.14, 0.24])]
            )
            valid = c[0][:, -2]
            obs = c[7][:, 2]
            w.writerow(
                [
                    i,
                    j,
                    float(valid.mean()),
                    float(obs.mean()),
                    float((valid - obs).square().mean()),
                    *evalpair(a, b, c, "greedy"),
                    *evalpair(a, b, c, "joint"),
                ]
            )
        f.flush()
print("done")
