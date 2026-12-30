"""Bit order (8,4,2,1) = expiry, margin, regret, rejection."""

import json, sys, time, math
import numpy as np, torch as t
from pathlib import Path
from domain import data, fit, forecast


def sub(z, mask):
    return tuple(x[mask] if x is not None else None for x in z)


def basis(x, d):
    parts = [t.ones_like(x[..., :1]), x, x.square()]
    if d:
        parts.append((x * x.abs()).clip(-4, 4))
    return t.cat(parts, -1)


def actions(z, q):
    if z[6].ndim == 2:
        return (q // 2) * 2 + (q % 2) * (z[6].gather(1, (q // 2) * 2) > 16)
    return q


def outcomes(z, q):
    q = actions(z, q)
    y = z[2].gather(1, q)
    count = (q // 2 + q % 2).float()
    return t.stack([y - 0.01 * count, z[3].gather(1, q), count, 1 - y], -1)


def metrics(u):
    return t.cat(
        [
            u.mean(0)[:, :3],
            u[:, :, 3].topk(math.ceil(len(u) * 0.1), dim=0).values.mean(0)[:, None],
        ],
        1,
    )


def predict(batches, cfg, deg, tail, I, arms):
    alpha, h, beta, rho, clip, threshold = cfg
    tr, *other = batches
    price = t.tensor([0.002, 0.006, 0.01, 0.02]).repeat(3)
    sw = t.tensor([0.0, 0.25, 1.0]).repeat_interleave(4)
    y, s = tr[2:4]
    W = y[..., None] + sw * s[..., None] - tail * (0.35 - y[..., None]).relu()
    early = W[:, 2] - W[:, 0]
    h0 = basis(tr[1], deg)
    X = basis(tr[0], deg)
    late = []
    C = t.zeros_like(early)
    for j in (0, 1):
        g = W[:, 2 * j + 1] - W[:, 2 * j]
        x = h0[:, j]
        late.append(fit(x, g, 10))
        if I:
            for i in (0, 1):
                f = 1 - i
                q = x[i::2] @ fit(x[f::2], g[f::2], 10) > price
                if tr[6].ndim == 2:
                    q = q & (tr[6][i::2, 2 * j, None] > 16)
                C[i::2] += (2 * j - 1) * q * (g[i::2] - price)
    target = early + alpha * C * (1 - tr[0][:, -1:]) if I else early
    m = t.empty_like(early)
    for i in (0, 1):
        m[i::2] = X[i::2] @ fit(X[1 - i :: 2], early[1 - i :: 2], 10) - price
    edge = (-m.abs() / h).exp()
    err = target - price
    regret = (err * m < 0) * ((err.abs() / 0.01).clamp(max=clip))
    out = {}
    for arm in arms:
        if bool(arm & 8) != I:
            continue
        weights = (
            (1 + (beta if arm & 4 else 0) * edge)
            * (1 + (rho if arm & 2 else 0) * regret)
        ).mean(1, keepdim=True)
        xt = X.T * (weights / weights.mean()).T
        theta = t.linalg.solve(xt @ X + 10 * t.eye(X.size(1)), xt @ target)

        def policy(z):
            e = basis(z[0], deg) @ theta > price
            x = basis(z[1], deg)
            l = t.where(e, x[:, 1] @ late[1], x[:, 0] @ late[0]) > price
            return 2 * e.long() + l.long() * (z[4][:, None] < 1)

        out[arm] = list(map(policy, other))
    return out


def panel(raw, enriched, cfg, full=True):
    arms = list(range(0, 16, 2)) if full else [0, 14]
    va, cal, te = raw[1:]
    pools = {a: [[t.arange(4).expand(len(z[0]), 4)] for z in raw[1:]] for a in arms}
    for I, bs in enumerate([raw, enriched]):
        for deg in range(2) if full else [0]:
            for tail in (0, 2):
                for a, preds in predict(bs, cfg, deg, tail, I, arms).items():
                    for lst, p in zip(pools[a], preds):
                        lst.append(p)
    selected = []
    for a in arms:
        p, c, q = [t.cat(l, 1) for l in pools[a]]
        v = metrics(outcomes(va, p))
        good = (v[:, 1] >= v[2, 1] - 0.005) & (v[:, 3] <= v[2, 3] + 0.005)
        k = v[:, 0].masked_fill(~good, -1e8).argmax()
        if a == 0:
            ks = v[:4, 0].argmax()
            static = (c[:, ks], q[:, ks])
        selected.append((c[:, k], q[:, k]))
    c, q = [t.stack(l, 1) for l in zip(*selected, static)]
    u = outcomes(cal, c)
    v = metrics(u)
    diff = u[:, :-1, 0] - u[:, [-1], 0]
    accept = (
        (diff.mean(0) > cfg[5] * diff.std(0) / math.sqrt(len(u)))
        & (v[:-1, 1] >= v[-1, 1] - 0.005)
        & (v[:-1, 3] <= v[-1, 3] + 0.005)
    )
    guarded = t.where(accept, q[:, :-1], q[:, [-1]])
    result = t.stack([q[:, :-1], guarded], 2).flatten(1)
    return t.cat([result, q[:, [-1]]], 1), accept


def enrich(bs):
    def raw(z):
        x, h, *rest = z
        p = z[7][:, :1]
        return t.cat([x, p], 1), t.cat([h, p[:, None, :].expand(-1, 2, -1)], 2), *rest

    return tuple(map(raw, bs)), forecast(raw(bs[0]), tuple(map(raw, bs)))


def experiment(seed, cfg, full=False):
    n = 1024 if full else 256
    z = [
        data(seed, range(4), n),
        data(seed + 4, [4, 5], n),
        data(seed + 8, [4, 5], n),
        data(seed + 12, [6, 7, 8] if full else [4, 5], 2 * n, full),
    ]
    a, b = enrich(z)
    dest = []
    yes = []
    for j in range(4):

        def split(bs):
            return [sub(x, x[4] == j / 3) for x in bs]

        raw = split(a)
        p, g = panel(raw, split(b), cfg, full)
        dest.append(outcomes(raw[-1], p))
        yes.append(g)
    return dict(
        values=t.stack([metrics(u) for u in [t.cat(dest), *dest]]).tolist(),
        accept=t.stack(yes).tolist(),
    )


def run(i, cfg, review):
    p = Path(f"dev{i:02}.json")
    assert not p.exists() and (i == 1 or Path(f"dev{i - 1:02}.json").exists())
    z = [experiment(41000000 + i * 100 + j * 16, cfg) for j in range(3)]
    p.write_text(json.dumps(dict(cfg=cfg, review=review, z=z)))
    a = np.array([v["values"] for v in z]) * 100
    d = a[:, :, 3] - a[:, :, 1]
    print(
        "guarded difference, SD, by delay, vs plain, accept",
        d[:, 0].mean(0).round(4),
        round(d[:, 0, 0].std(ddof=1), 4),
        d[:, :, 0].mean(0)[1:].round(3),
        round((a[:, 0, 3, 0] - a[:, 0, 0, 0]).mean(), 4),
        np.mean([v["accept"] for v in z], axis=(0, 1)).round(2),
    )


if __name__ == "__main__" and len(sys.argv) > 1:
    cfg = json.load(open("lock.json"))["cfg"]
    for j in map(int, sys.argv[1:]):
        z = experiment(43000000 + 16 * j, cfg, True)
        Path(f"cell{j:02}.json").write_text(json.dumps(z))
        print(j, flush=True)
