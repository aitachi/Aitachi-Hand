"""Independent per-row actors and critics; no cross-policy normalization."""

import torch as t

from servo import init, mean, phi, step

METHODS = ["ppo", "a2c", "trpo", "sac", "td3"]
SIG = 0.23


def actor(n):
    return t.tensor([-0.48, -0.46, 0.0, 0.0]).repeat(n, 1).requires_grad_()


@t.no_grad()
def trust(w, z, mu, a, adv):
    # exact four-dimensional empirical Fisher at the old Gaussian mean
    J = z * (1 - mu.square())[..., None]
    g = (J * ((a - mu) * adv)[..., None]).mean(1) / SIG**2
    F = J.transpose(1, 2) @ J / (J.size(1) * SIG**2) + 0.02 * t.eye(4)
    d = t.linalg.solve(F, g[..., None]).squeeze(-1)
    stepdir = d * (0.02 / (g * d).sum(1, keepdim=True).clamp_min(1e-10)).sqrt()
    chosen = w.clone()
    accepted = t.zeros(len(w), dtype=t.bool)
    actual = t.zeros(len(w))
    for i in range(7):
        cand = w + (0.5**i) * stepdir
        new = (z * cand[:, None, :]).sum(-1).tanh()
        kl = (new - mu).square().mean(1) / (2 * SIG**2)
        lr = ((a - mu).square() - (a - new).square()) / (2 * SIG**2)
        yes = (kl <= 0.01) & (((lr.exp() - 1) * adv).mean(1) > 0) & ~accepted
        actual = t.where(yes, kl, actual)
        chosen = t.where(yes[:, None], cand, chosen)
        accepted |= yes
    w.copy_(chosen)
    return actual


def on_policy(task, width, epochs, cross):
    n = len(task)
    task = task.repeat(3)
    ppo = actor(n)
    a2c = actor(n)
    trpo = actor(n).detach()
    b = t.zeros(3 * n, 5, requires_grad=True)
    opt = t.optim.Adam([ppo, b], lr=0.03)
    ac = t.optim.Adam([a2c], lr=0.04)
    history = []
    gates = []
    kls = []
    for _ in range(epochs):
        with t.no_grad():
            w = t.cat([ppo, a2c, trpo])
            x, v, k = init(task, width)
            records = []
            for j in range(32):
                z = phi(x, v)
                mu = (z * w[:, None, :]).sum(-1).tanh()
                a = mu + SIG * t.randn_like(x)
                x, v, _ = step(x, v, a, k, j)
                reward = -x * x - 0.12 * v * v - 0.015 * a.clamp(-1, 1).square()
                records.append((z, mu, a, reward))
            history.append(t.stack([row[-1] for row in records]).mean((0, 2)))
            R = 0.0
            ret = []
            for row in records[::-1]:
                R = row[-1] + 0.95 * R
                ret.append(R)
            y = t.cat(ret[::-1], 1)
            z, mu, a = [t.cat([row[i] for row in records], 1) for i in range(3)]
            vf = t.cat([z.abs(), t.ones_like(z[..., :1])], -1)
            adv = y - (vf * b[:, None, :]).sum(-1)
            if cross is not None:
                adv, alpha = adjust(vf, y, adv, z, mu, a, width, cross)
                gates.append(alpha)
            adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-6)
        sl = slice(2 * n, None)
        kls.append(trust(trpo, z[sl], mu[sl], a[sl], adv[sl]))
        for i in range(4):
            last = 2 * n if i == 0 else n
            new = (z[:last] * t.cat([ppo, a2c])[:last, None, :]).sum(-1).tanh()
            logp = -(a[:last] - new).square() / (2 * SIG**2)
            r = (
                (logp[:n] + (a[:n] - mu[:n]).square() / (2 * SIG**2))
                .clamp(-15, 15)
                .exp()
            )
            loss = -t.minimum(r * adv[:n], r.clamp(0.8, 1.2) * adv[:n]).mean(1).sum()
            if i == 0:
                loss -= (logp[n:] * adv[n : 2 * n]).mean(1).sum()
            loss += 0.1 * ((vf * b[:, None, :]).sum(-1) - y).square().mean(1).sum()
            opt.zero_grad()
            ac.zero_grad()
            loss.backward()
            opt.step()
            if i == 0:
                ac.step()
    return (
        t.cat([ppo, a2c, trpo]).detach(),
        t.stack(history, 1),
        t.stack(kls, 1),
        t.stack(gates, 1) if gates else t.zeros_like(t.stack(history, 1)),
    )


def adjust(vf, y, adv, z, mu, a, width, c):
    # Residual prediction relative to pooled ridge. Opposite-fold estimates choose trust.
    n = len(y)

    def fold(x):
        return (
            x.reshape(n, 32, 2, width // 2, -1)
            .transpose(1, 2)
            .reshape(n, 2, -1, x.shape[-1])
        )

    x = fold(vf)
    target = fold(y[..., None])
    leverage = (
        ((a - mu) / SIG).square() * (1 - mu.square()).square() * z.square().sum(-1)
    )
    w = fold(leverage[..., None])
    w = (w / (w.mean((1, 2), keepdim=True) + 1e-6)).clamp(0, c.get("cap", 6))

    def solve(h, weight, l):
        xt = (h * weight).transpose(-1, -2)
        g = xt @ h
        v = xt @ target
        eye = t.eye(h.shape[-1])
        beta = t.linalg.solve_ex(g + l * eye, v).result
        pool = t.linalg.solve_ex(g.sum(1, True) + 2 * l * eye, v.sum(1, True)).result
        return h @ beta.flip(1), h @ pool

    old, base = solve(x, 1.0, 1.0)
    if c.get("type") == "base":
        return unfold(target - base, width), t.zeros(n)
    f = fold(z)
    features = c.get("features", 1)
    h = x
    if features >= 1:
        h = t.cat([x, f[:, :, :, :1] * f[:, :, :, 1:2]], 3)
    if features >= 2:
        h = t.cat([h, f[:, :, :, :2]], 3)
    if features >= 3:
        time = (
            t.linspace(-1, 1, 32)
            .repeat_interleave(width // 2)[None, None, :, None]
            .expand(n, 2, -1, 1)
        )
        h = t.cat([h, time, time * h[:, :, :, :2]], 3)
    # Use disagreement on identical inputs to regularize ill-conditioned updates.
    if c.get("gcv"):
        # weighted centering leaves intercept unpenalized
        H = h.flatten(1, 2)
        X = t.cat([H[:, :, :4], H[:, :, 5:]], 2)
        X = (X - X.mean(1, True)) / X.std(1, keepdim=True).clamp_min(1e-5)
        Y = y - y.mean(1, True)
        Xt = X.transpose(1, 2)
        g = Xt @ X
        v = Xt @ Y.unsqueeze(-1)
        vals = []
        slopes = []
        for reg in [0.03, 0.3, 3.0, 30.0, 300.0]:
            inv = t.linalg.inv_ex(g + reg * t.eye(g.size(-1))).inverse
            beta = inv @ v
            rss = (Y.square().sum(1) - (beta * (v + reg * beta)).sum((1, 2))).clamp_min(
                0
            )
            df = 1 + (g * inv).sum((1, 2))
            vals.append(rss / (1 - df / Y.size(1)).square())
            slopes.append(beta)
        idx = t.stack(vals, 1).argmin(1)
        coef = t.stack(slopes, 1)[t.arange(n), idx]
        return Y - (X @ coef).squeeze(2), idx.float()
    weight = c.get("weight", 0.65)
    wt = 1 - weight + weight * w
    xt = (h * wt).transpose(-1, -2)
    g = xt @ h
    v = xt @ target
    eye = t.eye(h.shape[-1])
    ridge = c.get("ridge", 0.35)
    beta = t.linalg.solve_ex(g + ridge * eye, v).result
    own = h @ beta
    alt = h @ beta.flip(1)

    def avg(x):
        return x.mean((1, 2, 3), keepdim=True)

    dis = avg(wt * (own - alt).square()) / (avg(wt * target.square()) + 1e-7)
    if c.get("diag", 0):
        # penalize directions whose two estimates disagree
        zeta = (beta - beta.flip(1)).square().mean(1, True)
        eye = eye * (1 + c["diag"] * zeta / (zeta.mean(2, True) + 1e-7))
    lam = ridge * (1 + c.get("dynamic", 0) * dis.clamp(max=1))
    pool = t.linalg.solve_ex(g.sum(1, True) + 2 * lam * eye, v.sum(1, True)).result
    pred = h @ pool
    if c.get("cross", 0):
        pred = pred + c["cross"] * (alt - pred)
    if "mix" in c:
        pred = base + c["mix"] * (pred - base)
    alpha = lam.flatten()
    return unfold(target - pred, width), alpha


def unfold(x, width):
    return x.reshape(len(x), 2, 32, width // 2).transpose(1, 2).reshape(len(x), -1)


import numpy as np, json, time, sys
from pathlib import Path

R = Path("runs")


def trial(tasks, seed, c, epochs=48, width=96):
    t.manual_seed(seed)
    start = time.perf_counter()
    w, h, kl, gate = on_policy(tasks, width, epochs, c)
    t.cuda.synchronize()
    seconds = time.perf_counter() - start
    with t.no_grad():
        t.manual_seed(seed + 500000)
        x, v, k = init(tasks.repeat(3), 1024)
        ret = 0
        for j in range(32):
            u = mean(w, x, v)
            x, v, _ = step(x, v, u, k, j)
            ret = ret - x * x - 0.12 * v * v - 0.015 * u * u
        en = x * x + 0.18 * v * v
        score = t.exp(-en / 0.06)
        metrics = t.stack(
            [
                score.mean(1),
                (en < 0.04).float().mean(1),
                score.topk(52, largest=False).values.mean(1),
                ret.mean(1),
                gate.mean(1),
            ],
            1,
        )
        return {
            k: v.cpu().numpy()
            for k, v in dict(w=w, h=h, kl=kl, gate=gate, metrics=metrics).items()
        } | dict(seconds=seconds)


FIXED = dict(features=3, weight=0.65, ridge=0.35)


def run(i, c):
    assert 1 <= i <= 20 and not (R / f"r{i}.json").exists()
    assert i == 1 or (R / f"review{i - 1}.md").is_file()
    task = t.arange(4).repeat(4)
    a, b = [trial(task, 6510000 + i, u) for u in [FIXED, FIXED | c]]
    assert np.array_equal(a["h"][:, 0], b["h"][:, 0])
    delta = (b["metrics"] - a["metrics"]).reshape(3, -1, 5).mean(1) * 100
    assert np.isfinite(delta).all()
    np.savez_compressed(
        R / f"r{i}.npz",
        **{k + str(j): v for j, row in enumerate([a, b]) for k, v in row.items()},
    )
    result = dict(
        i=i,
        c=c,
        rows=delta.tolist(),
        rank=[float(delta[:, 0].min()), float(delta[:, 0].mean())],
    )
    (R / f"r{i}.json").write_text(json.dumps(result, indent=2))
    print(i, delta.round(3), flush=True)


if __name__ == "__main__":
    t.set_default_device("cuda")
    if not sys.flags.interactive:
        run(*json.loads(input()))
