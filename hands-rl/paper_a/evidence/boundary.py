import torch as t, numpy as np, json
from snapshot import snapshots, on_policy, FIXED, SIG, init, step, phi


def gradients(w, n, seed, raw=False):
    t.manual_seed(seed)
    x, v, k = init(t.full((n,), plant), 128)
    rec = []
    for j in range(32):
        z = phi(x, v)
        mu = (z * w).sum(-1).tanh()
        eps = t.randn_like(mu)
        a = mu + SIG * eps
        score = z * (eps * (1 - mu.square()) / SIG)[..., None]
        x, v, _ = step(x, v, a, k, j)
        rec.append((z, score, -x * x - 0.12 * v * v - 0.015 * a.clamp(-1, 1).square()))
    g = 0
    ys = []
    for z, s, r in rec[::-1]:
        g = r + 0.95 * g
        ys.append(g)
    y = t.stack(ys[::-1], 1).unsqueeze(-1)
    s = t.stack([r[1] for r in rec], 1)
    if raw:
        return (s * y).mean((1, 2))
    z = t.stack([r[0] for r in rec], 1)
    time = t.linspace(-1, 1, 32)[None, :, None, None].expand(n, 32, 128, 1)
    x = t.cat([z.abs(), t.ones_like(time)], 3)
    h = t.cat(
        [
            x,
            z[:, :, :, :1] * z[:, :, :, 1:2],
            z[:, :, :, :2],
            time,
            time * x[:, :, :, :2],
        ],
        3,
    )

    def fold(a):
        return a.reshape(n, 32, 4, 32, -1).transpose(1, 2).reshape(n, 4, 1024, -1)

    s, y, x, h = map(fold, [s, y, x, h])

    def predict(a, weighted, lam):
        parts = []
        for j in range(4):
            idx = [i for i in range(4) if i != j]
            X = a[:, idx].flatten(1, 2)
            Y = y[:, idx].flatten(1, 2)
            W = s[:, idx].flatten(1, 2).square().sum(-1, True)
            W = 0.35 + 0.65 * (W / W.mean(1, True).clamp_min(1e-9)).clamp(max=6)
            A = (X * W if weighted else X).transpose(1, 2)
            parts.append(
                a[:, j] @ t.linalg.solve(A @ X + lam * t.eye(X.size(-1)), A @ Y)
            )
        return (s * (y - t.stack(parts, 1))).mean((1, 2))

    return t.stack([predict(x, False, 1.5), predict(h, True, 0.525)])


def run(w, i):
    ref = gradients(w, 1024, 96500 + i, True).mean(0)
    cal = gradients(w, 128, 97500 + i)
    test = gradients(w, 256, 98500 + i)

    def alpha(x, center):
        a, b = x
        d = b - a
        return float((((center - a) * d).sum() / d.square().sum()).clamp(0, 1.2))

    feasible = alpha(cal, cal.mean((0, 1)))
    oracle = alpha(test, ref)
    result = {}
    for k, c in dict(
        fixed=1,
        upper=1.2,
        base=0,
        estimated=feasible,
        shrink=0.5 * (1 + feasible),
        oracle=oracle,
    ).items():
        g = test[0] + c * (test[1] - test[0])
        result[k] = dict(
            alpha=c,
            mse=float((g - ref).square().sum(1).mean()),
            bias=float((g.mean(0) - ref).norm()),
            trace=float(g.var(0).sum()),
            cos=float(t.nn.functional.cosine_similarity(g, ref[None]).mean()),
        )
    return result


if __name__ == "__main__":
    t.set_default_device("cuda")
    results = []
    for plant in range(9):
        snapshots.clear()
        t.manual_seed(195500 + plant)
        on_policy(t.tensor([plant]), 128, 96, FIXED)
        with t.no_grad():
            results.extend(
                run(snapshots[j][0], 1000 + plant * 3 + i)
                for i, j in enumerate([0, 47, 95])
            )
    open("boundary.json", "w").write(json.dumps(results, indent=2))
