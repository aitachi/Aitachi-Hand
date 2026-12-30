import torch as t, numpy as np, json, sys, time
from pathlib import Path
from phaseworld import simulate

t.set_default_device("cuda")
t.backends.cuda.matmul.allow_tf32 = False
M = t.tensor(np.load("motors.npy"))


# repeated controllers, not training seeds
def data(seed, tasks, n, test=False):
    ids = t.tensor(tasks).repeat(3)
    lib = (
        ids,
        t.arange(3).repeat_interleave(len(tasks)),
        M.reshape(3, 3, 4)[:, [i % 3 for i in tasks]].reshape(-1, 4),
    )
    rows = []
    for j, d in enumerate([0, 4, 8, 12]):
        z = simulate(
            lib,
            n,
            seed + j,
            0.24 if test else 0.14,
            d,
            False,
            1.22 if test else 1.0,
            2 if test else 1.0,
            0.004 if test else 0.0,
            0.75 if test else 1.0,
        )
        # four schedules: skip, late, early, both
        y, s = z["y"][:, 1::2], z["ok"][:, 1::2]
        x = z["f0"]
        h = z["f1"].transpose(0, 1)
        rows.append(
            (
                x,
                h,
                y,
                s,
                t.full_like(x[:, 0], d / 12),
                z["task"],
                z["event"],
                z["forecast"],
            )
        )
    return tuple(map(t.cat, zip(*rows)))


def features(x, d, degree):
    fs = [x, x * x] if degree else [x]
    if degree == 2:
        fs.append((x * x.abs()).clip(-4, 4))
    if degree == 3:
        fs.append(x * x.roll(1, -1))
    a = t.cat(fs + [t.ones_like(x[..., :1])], -1)
    return t.cat(
        [a * (d == i / 3).float().reshape(-1, *([1] * (a.ndim - 1))) for i in range(4)],
        -1,
    )


def fit(x, y, r):
    return t.linalg.solve(x.T @ x + t.eye(x.size(1)) * r, x.T @ y)


def forecast(tr, batches):
    def basis(b):
        a = t.cat([b[0], b[7][:, :1]], 1)
        return t.cat([a, a * a, t.ones_like(a[:, :1])], 1)

    coef = fit(basis(tr), tr[7][:, 1:], 10)

    def apply(b):
        hazard, survive = (basis(b) @ coef).clip(0, 1).unbind(1)
        f = t.stack([hazard, survive, hazard * (1 - survive)], 1)
        x, h, *rest = b
        return (t.cat([x, f], 1), t.cat([h, f[:, None, :].expand(-1, 2, -1)], 2), *rest)

    return tuple(map(apply, batches))


def train(tr, va, te, cfg, mode):
    # 12 calibrated prices/risk multipliers, identical selection metric
    wt = t.tensor([0.0, 0.25, 1.0]).repeat_interleave(4)
    price = t.tensor([0.002, 0.006, 0.01, 0.02]).repeat(3)
    deg, r, tail, shrink, margin = cfg[:5]
    alpha, cap = cfg[5:7] or (1, 100)

    def unpack(batch):
        x, h, y, s, d, *_ = batch
        return (
            features(x, d, deg),
            features(h, d, deg),
            y[..., None] + wt * s[..., None] - tail * (0.35 - y[..., None]).relu(),
        )

    x, h, u = unpack(tr)
    a, b = h.unbind(1)
    gain = u[:, 1::2] - u[:, ::2]
    B = [fit(f, g, r) for f, g in zip([a, b], gain.unbind(1))]
    # cross-fit continuation policy to avoid reusing the same outcome to choose and score
    cont = u[:, ::2].clone()
    if mode != "greedy":
        for i in [0, 1]:
            for j, f in enumerate([a, b]):
                pred = f[i::2] @ fit(f[1 - i :: 2], gain[1 - i :: 2, j], r)
                cont[i::2, j] += (pred * shrink > price) * (gain[i::2, j] - price)
    base = u[:, 2] - u[:, 0]
    A = fit(x, base, r)
    C = fit(x, cont[:, 1] - cont[:, 0] - base, r)
    if len(cfg) > 7:
        contrast = cont[:, 1] - cont[:, 0] - base
        D = fit(x[::2], contrast[::2], r / 2) - fit(x[1::2], contrast[1::2], r / 2)

    def apply(batch):
        x, h, _ = unpack(batch)
        d = batch[4]
        delta = x @ C
        if len(cfg) > 7:
            delta = delta.sign() * (delta.abs() - cfg[7] * (x @ D).abs()).relu()
        age = batch[0][:, -2:-1]
        risk = batch[0][:, -3:-2]
        scale, zero, pen, bonus = cfg[8:12]
        factor = t.where(d[:, None] == 0, zero, scale)
        correction = factor * (
            delta.clip(-cap * price, cap * price)
            + price * (bonus * (age - 0.8) - pen * (risk - 0.5))
        )
        if len(cfg) > 13:
            # nested uncertainty gate, no continuation beyond horizon
            radius = cfg[13] * (x @ D).abs()
            correction = t.where(
                (correction.abs() > radius) & (d[:, None] < 1), correction, 0.0
            )
            if len(cfg) > 14:
                correction = correction * (1 - risk * (1 - age)).pow(cfg[14])
        e = x @ A + (correction if mode != "greedy" else 0) > price
        l = t.where(e, h[:, 1] @ B[1], h[:, 0] @ B[0]) * shrink > price
        return e.long() * 2 + l.long() * (d[:, None] < 1)

    return apply(va), apply(te)


def metrics(batch, q):
    y, s = batch[2:4]
    y, s = y.gather(1, q), s.gather(1, q)
    count = (q // 2 + q % 2).float()
    return t.stack(
        [
            y - 0.01 * count,
            s,
            count,
            (0.35 - y).relu(),
            y,
            (q >= 2).float(),
            (q % 2).float(),
        ],
        -1,
    )


def choose(va, q):
    z = metrics(va, q).mean(0)
    ref = metrics(va, t.full_like(q[:, :1], 2)).mean(0)[0]
    return (
        z[:, 0]
        - 2 * (ref[1] - z[:, 1] - 0.005).relu()
        - 2 * (z[:, 3] - ref[3] - 0.002).relu()
    ).argmax()


def evaluate(seed, cfg, test=False, n=512):
    tr = data(seed, range(4), n)
    va = data(seed + 4, [4, 5], n)
    te = data(seed + 8, [6, 7, 8] if test else [4, 5], n * 2, test)
    tr, va, te = forecast(tr, (tr, va, te))
    out = {}
    out["brier"] = ((te[0][:, -3:-1] - te[7][:, 1:]) ** 2).mean(0).tolist()
    out["constant"] = ((tr[7][:, 1:].mean(0) - te[7][:, 1:]) ** 2).mean(0).tolist()

    def record(name, q, k):
        m = metrics(te, q.reshape(-1, 1))[:, 0]
        groups = (
            [t.ones_like(te[4], dtype=t.bool)]
            + [te[4] == i / 3 for i in range(4)]
            + [te[5] == i for i in ([6, 7, 8] if test else [4, 5])]
            + [te[6] == 18, te[6] != 18]
        )

        # empirical CVaR of loss at 90%
        def row(v):
            return t.cat(
                [
                    v.mean(0),
                    (1 - v[:, 4])
                    .topk(int(np.ceil(len(v) * 0.1)))
                    .values.mean()
                    .view(1),
                ]
            )

        out[name] = [int(k), t.stack([row(m[g]) for g in groups]).tolist()]

    for k, name in enumerate(["skip", "late", "early", "both"]):
        record(name, t.full_like(te[5], k), k)
    original = (tr, va, te)
    for mode in (
        ["greedy", "joint", "uncappedZero", "noDiscount", "rawWarning", "noSignal"]
        if test
        else ["greedy", "joint"]
    ):
        tr, va, te = original
        if mode in ["rawWarning", "noSignal"]:

            def strip(b):
                x, h, *rest = b
                x, h = x.clone(), h.clone()
                x[:, -3:] = 0
                h[:, :, -3:] = 0
                if mode == "rawWarning":
                    x[:, -3] = b[7][:, 0]
                    h[:, :, -3] = b[7][:, :1]
                return x, h, *rest

            tr, va, te = map(strip, original)
        active = cfg.copy()
        if mode == "uncappedZero":
            active[9] = 1
        if mode == "noDiscount":
            active[14] = 0
        policy = "greedy" if mode in ["rawWarning", "noSignal"] else mode

        grid = [active[:2] + [tail] + active[3:] for tail in [0, 2]]
        if test:
            grid += [[2, 10] + c[2:] for c in grid[:2]]
        pairs = [train(tr, va, te, c, policy) for c in grid]
        p, q = [
            t.cat([t.full_like(batch[5][:, None], 2), *arr], 1)
            for batch, arr in zip((va, te), zip(*pairs))
        ]
        v = metrics(va, p)
        tail = (1 - v[:, :, 4]).topk(int(np.ceil(len(v) * 0.1)), dim=0).values.mean(0)
        z = v.mean(0)
        good = (z[:, 1] >= z[0, 1] - 0.005) & (tail <= tail[0] + 0.005)
        k = z[:, 0].masked_fill(~good, -100).argmax()
        if len(cfg) > 12:
            picks = []
            for u in range(4):
                z0 = v[va[4] == u / 3]
                zz = z0.mean(0)
                loss = (
                    (1 - z0[:, :, 4])
                    .topk(int(np.ceil(len(z0) * 0.1)), dim=0)
                    .values.mean(0)
                )
                feasible = (zz[:, 1] >= zz[0, 1] - 0.005) & (loss <= loss[0] + 0.005)
                picks.append(zz[:, 0].masked_fill(~feasible, -100).argmax())
            idx = t.stack(picks)
            record(mode, q.gather(1, idx[(te[4] * 3).round().long(), None])[:, 0], -1)
            out[mode][0] = idx.tolist()
        else:
            record(mode, q[:, k], k)
    return out


def run(i, cfg, reason):
    p = Path("r%02d.json" % i)
    assert not p.exists() and (i == 1 or Path("r%02d.json" % (i - 1)).exists())
    start = time.time()
    rows = [evaluate(26600000 + i * 100 + j * 12, cfg) for j in range(3)]
    p.write_text(
        json.dumps(dict(cfg=cfg, reason=reason, seconds=time.time() - start, rows=rows))
    )
    for a in ["greedy", "early"]:
        z = np.array([np.array(m["joint"][1]) - m[a][1] for m in rows]) * 100
        print(
            a,
            np.round(z.mean(0)[0, [0, 1, 2, 3, 7]], 3),
            "sd",
            round(z[:, 0, 0].std(), 3),
            "delays",
            z.mean(0)[1:5, 0].round(2),
        )


if __name__ == "__main__" and len(sys.argv) > 1:
    cfg = json.load(open("lock.json"))["cfg"]
    for j in map(int, sys.argv[1:]):
        st = time.time()
        z = evaluate(27800000 + 12 * j, cfg, True, 1024)
        Path("test%02d.json" % j).write_text(
            json.dumps(dict(seed=j, seconds=time.time() - st, rows=z))
        )
        print(j, time.time() - st, flush=True)
