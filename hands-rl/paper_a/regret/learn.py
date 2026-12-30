from domain import data, forecast, fit
import torch as t, numpy as np, json, sys, time
from pathlib import Path


def basis(x, deg):
    a = [x, t.ones_like(x[..., :1])]
    if deg:
        a.append(x.square())
    if deg == 2:
        a.append((x * x.abs()).clip(-4, 4))
    return t.cat(a, -1)


def view(b, mask):
    return tuple(a[mask] if a is not None else None for a in b)


def branch(tr, va, te, cfg, degree, tail):
    alpha, weight, width, regret, cap = cfg
    price = t.tensor([0.002, 0.006, 0.01, 0.02]).repeat(3)
    w = t.tensor([0.0, 0.25, 1.0]).repeat_interleave(4)
    y, s = tr[2:4]
    u = y[..., None] + s[..., None] * w - tail * (0.35 - y[..., None]).relu()
    x = basis(tr[0], degree)
    h = basis(tr[1], degree)
    b = u[:, 2] - u[:, 0]
    c = t.zeros_like(b)
    late = []
    for j in [0, 1]:
        f = h[:, j]
        g = u[:, 2 * j + 1] - u[:, 2 * j]
        late.append(fit(f, g, 10))
        for i in [0, 1]:
            alt = 1 - i
            choose = f[i::2] @ fit(f[alt::2], g[alt::2], 10) > price
            c[i::2] += (2 * j - 1) * choose * (g[i::2] - price)
    A = fit(x, b, 10)
    # out-of-fold myopic margin, common influence weights across configurations
    margin = t.empty_like(b)
    for i in [0, 1]:
        margin[i::2] = x[i::2] @ fit(x[1 - i :: 2], b[1 - i :: 2], 10) - price
    label = b + alpha * c - price
    influence = t.exp(-margin.abs() / width)
    wrong = (label * margin < 0).float()
    factor = (
        1 + weight * influence + regret * wrong * (label.abs() / 0.01).clamp(max=cap)
    ).mean(1, keepdim=True)
    factor = factor / factor.mean()
    xt = x.T * factor.T
    F = t.linalg.solve(xt @ x + 10 * t.eye(x.size(1)), xt @ (label + price))

    def apply(batch):
        x0 = basis(batch[0], degree)
        f = basis(batch[1], degree)
        l0 = f[:, 0] @ late[0] > price
        l1 = f[:, 1] @ late[1] > price

        def pick(e):
            return 2 * e.long() + t.where(e, l1, l0).long() * (batch[4][:, None] < 1)

        return pick(x0 @ A > price), pick(x0 @ F > price)

    return apply(va), apply(te)


def outcomes(z, q):
    if z[7] is None and z[6].ndim == 2:
        # Only the long-horizon adapter has a late decision at 16.
        eligible = z[6].gather(1, 2 * (q // 2)) > 16
        q = 2 * (q // 2) + (q % 2) * eligible.long()
    y = z[2].gather(1, q)
    s = z[3].gather(1, q)
    cnt = (q // 2 + q % 2).float()
    return t.stack([y - 0.01 * cnt, s, cnt, 1 - y], -1)


def stats(z, q):
    m = outcomes(z, q)
    tail = m[:, :, 3].topk(int(np.ceil(len(m) / 10)), dim=0).values.mean(0)
    return t.cat([m.mean(0)[:, :3], tail[:, None]], 1)


def select(v, idx):
    good = (v[:, 1] >= v[idx, 1] - 0.005) & (v[:, 3] <= v[idx, 3] + 0.005)
    return v[:, 0].masked_fill(~good, -1e9).argmax()


def compare(tr, va, te, cfg, full=False, diagnose=False):
    baseline = [1, 2] if full else [1]
    pairs = [branch(tr, va, te, cfg, deg, tail) for deg in baseline for tail in [0, 2]]

    def stack(z, i, j):
        return t.cat(
            [t.arange(4).expand(len(z[0]), 4), *[pair[i][j] for pair in pairs]], 1
        )

    q = []
    picks = []
    for arm in [0, 1]:
        z = stack(va, 0, arm)
        v = stats(va, z)
        k = select(v, 2)
        if arm == 0:
            q.extend([v[:4, 0].argmax().expand(len(te[0])), t.full_like(te[5], 2)])
        picks.append(k)
        q.append(stack(te, 1, arm)[:, k])
    if diagnose:
        q.append(stack(te, 1, 1)[:, picks[0]])
        q.append(stack(te, 1, 0)[:, picks[1]])
    return t.stack(q, 1)


def experiment(seed, cfg, full=False):
    n = 1024 if full else 256
    tr = data(seed, range(4), n)
    va = data(seed + 4, [4, 5], n)
    te = data(seed + 8, [6, 7, 8] if full else [4, 5], 2 * n, full)
    tr, va, te = forecast(tr, (tr, va, te))
    q = t.empty(len(te[0]), 4, dtype=t.long)
    masks = [te[4] == j / 3 for j in range(4)]
    for j, mask in enumerate(masks):
        q[mask] = compare(
            view(tr, tr[4] == j / 3),
            view(va, va[4] == j / 3),
            view(te, mask),
            cfg,
            full,
        )
    groups = [
        t.ones_like(te[4], dtype=t.bool),
        *masks,
        *[te[5] == k for k in ([6, 7, 8] if full else [4, 5])],
    ]
    return [stats(view(te, g), q[g]).tolist() for g in groups]


def run(i, cfg, reason):
    p = Path("dev%02d.json" % i)
    assert not p.exists() and (i == 1 or Path("dev%02d.json" % (i - 1)).exists())
    z = np.array([experiment(30100000 + i * 100 + 12 * j, cfg) for j in range(3)])
    p.write_text(json.dumps(dict(i=i, cfg=cfg, review=reason, z=z.tolist())))
    d = 100 * (z[:, :, 3] - z[:, :, 2])
    print(
        "mean,sd,latencies",
        d[:, 0].mean(0).round(4),
        round(d[:, 0, 0].std(ddof=1), 4),
        d[:, 1:5, 0].mean(0).round(4),
    )


if __name__ == "__main__" and len(sys.argv) > 1:
    cfg = json.load(open("lock.json"))["cfg"]
    for i in map(int, sys.argv[1:]):
        a = experiment(31600000 + i * 12, cfg, True)
        Path("confirm%02d.json" % i).write_text(json.dumps(a))
        print(i, flush=True)
