import trial as m, numpy as np, json, csv, torch as t
from pathlib import Path

t.set_default_device("cpu")
t.set_num_threads(1)
cfg = json.load(open("lock.json"))["cfg"]
tasks = "walker hopper ant fetch inner".split()


def read(task, i):
    with np.load(f"{task}_{i}.npz") as z:
        a = z["cases"]
        assert np.isfinite(a).all() and a[:, :, 8].min() >= 2
        assert np.allclose(a[:, ::2, 6], a[:, 1::2, 6])
        assert np.allclose(a[:, :, 5], a[:, :1, 5])
        return a


A = {task: [read(task, i) for i in range(10)] for task in tasks}


def convert(block):
    a = t.tensor(np.concatenate(block), dtype=t.float32)
    # Stable delay blocks keep both latencies represented in both parity folds.
    a = a[t.argsort(a[:, 0, 3], stable=True)]
    assert all(set(a[i::2, 0, 3].tolist()) == {0.0, 2.0} for i in range(2))
    x = a[:, 0]
    h0 = t.tanh(x[:, 5:6])
    x0 = t.cat([x[:, 4:5], h0], 1)
    h = t.cat([x0[:, None, :].expand(-1, 2, -1), t.tanh(a[:, ::2, 6:7])], 2)
    label = t.stack([x[:, 2], x[:, 7], 1 - x[:, 7]], 1)
    return x0, h, a[:, :, 0], a[:, :, 1], x[:, 3] / 6, None, None, label


def score(tr, va, te):
    tr, va, te = m.forecast(tr, (tr, va, te))
    for mode in ["greedy", "joint", "early", "late", "skip", "both", "static"]:
        if mode in ["greedy", "joint"]:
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
            for j in [0, 1]:
                z = v[va[4] == j / 3]
                mean = z.mean(0)
                tail = (
                    (1 - z[:, :, 4])
                    .topk(int(np.ceil(len(z) * 0.1)), dim=0)
                    .values.mean(0)
                )
                good = (mean[:, 1] >= mean[0, 1] - 0.005) & (tail <= tail[0] + 0.005)
                picks.append(mean[:, 0].masked_fill(~good, -100).argmax())
            q = q.gather(1, t.stack(picks)[(te[4] * 3).round().long(), None])
        elif mode == "static":
            p = t.arange(4).expand(len(va[0]), 4)
            v = m.metrics(va, p)
            best = t.stack([v[va[4] == j / 3, :, 0].mean(0).argmax() for j in (0, 1)])
            q = best[(te[4] * 3).round().long(), None]
        else:
            q = t.full((len(te[0]), 1), ["skip", "late", "early", "both"].index(mode))
        val = m.metrics(te, q)[:, 0]
        yield [
            mode,
            *val.mean(0).tolist(),
            val[te[4] == 0, 0].mean().item(),
            val[te[4] > 0, 0].mean().item(),
        ]


with open("external.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "task seed split arm net success reads shortfall score early late d0 delayed".split()
    )
    for task in tasks:
        for i in range(10):
            for split in ["local", "transfer"]:

                def batch(ids):
                    sources = (
                        [task] if split == "local" else [s for s in tasks if s != task]
                    )
                    return convert([A[s][(i + j) % 10] for s in sources for j in ids])

                for row in score(
                    batch(range(3, 10)), batch([1, 2]), convert([A[task][i]])
                ):
                    w.writerow([task, i, split, *row])
        print(task, flush=True)
