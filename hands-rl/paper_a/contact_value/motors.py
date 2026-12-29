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


def on_policy(task, width, epochs):
    n = len(task)
    task = task.repeat(3)
    ppo = actor(n)
    a2c = actor(n)
    trpo = actor(n).detach()
    b = t.zeros(3 * n, 5, requires_grad=True)
    opt = t.optim.Adam([ppo, b], lr=0.03)
    ac = t.optim.Adam([a2c], lr=0.04)
    history = []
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
    return t.cat([ppo, a2c, trpo]).detach(), t.stack(history, 1), t.stack(kls, 1)


def critics(n):
    return [
        t.randn(2 * n, 9, 32) / 3,
        t.zeros(2 * n, 1, 32),
        t.randn(2 * n, 32, 1) * 0.04,
        t.zeros(2 * n, 1, 1),
    ]


def qval(params, x, v, a):
    z = t.stack([x, v, a, x * x, v * v, a * a, x * v, x * a, v * a], -1).repeat(2, 1, 1)
    W, b, V, c = params
    return (((z @ W + b).tanh() @ V + c).squeeze(-1)).chunk(2)


def sample(w, ls, x, v):
    mu = (phi(x, v) * w[:, None, :]).sum(-1)
    eps = t.randn_like(mu)
    raw = mu + ls.exp() * eps
    act = raw.tanh()
    logp = (
        -0.5 * eps.square()
        - ls
        - 0.91893853
        - 2 * (0.69314718 - raw - t.nn.functional.softplus(-2 * raw))
    )
    return act, logp


def off_policy(keys, width, epochs):
    n = len(keys)
    task = keys.repeat(2)
    sac = actor(n)
    td = actor(n)
    target = td.detach().clone()
    logstd = t.full((n, 1), -1.35, requires_grad=True)
    q = [p.requires_grad_() for p in critics(2 * n)]
    qt = [p.detach().clone() for p in q]
    qa = t.optim.Adam(q, lr=0.004)
    sa = t.optim.Adam([sac, logstd], lr=0.008)
    ta = t.optim.Adam([td], lr=0.014)
    memory = t.empty(2 * n, 8 * 32 * width, 7)
    batch = 16384
    row = t.arange(2 * n)[:, None]
    scores = []
    for e in range(epochs):
        with t.no_grad():
            x, v, k = init(task, width)
            roll = []
            for j in range(32):
                a1, _ = sample(sac, logstd, x[:n], v[:n])
                a2 = (mean(td, x[n:], v[n:]) + 0.19 * t.randn_like(x[n:])).clamp(-1, 1)
                a = t.cat([a1, a2])
                xn, vn, _ = step(x, v, a, k, j)
                r = -xn.square() - 0.12 * vn.square() - 0.015 * a.square()
                roll.append(
                    t.stack(
                        [x, v, a, r, xn, vn, t.full_like(x, 0.95 if j < 31 else 0.0)],
                        -1,
                    )
                )
                x, v = xn, vn
            scores.append(t.stack([r[..., 3] for r in roll]).mean((0, 2)))
            ptr = (e % 8) * 32 * width
            memory[:, ptr : ptr + 32 * width] = t.cat(roll, 1)
        for it in range(16):
            x, v, a, r, xn, vn, discount = memory[
                row, t.randint(0, min(8, e + 1) * 32 * width, (2 * n, batch))
            ].unbind(-1)
            with t.no_grad():
                a1, lp = sample(sac, logstd, xn[:n], vn[:n])
                a2 = (
                    mean(target, xn[n:], vn[n:])
                    + (0.2 * t.randn_like(xn[n:])).clamp(-0.5, 0.5)
                ).clamp(-1, 1)
                val = t.minimum(*qval(qt, xn, vn, t.cat([a1, a2])))
                val[:n] -= 0.025 * lp
                y = r + discount * val
            loss = sum((a_q - y).square().mean(1).sum() for a_q in qval(q, x, v, a))
            qa.zero_grad()
            loss.backward()
            qa.step()
            a1, lp = sample(sac, logstd, x[:n], v[:n])
            a2 = mean(td, x[n:], v[n:])
            q1, q2 = qval([p.detach() for p in q], x, v, t.cat([a1, a2]))
            loss = (0.025 * lp - t.minimum(q1[:n], q2[:n])).mean(1).sum()
            if it % 2:
                loss -= q1[n:].mean(1).sum()
            sa.zero_grad()
            ta.zero_grad()
            loss.backward()
            sa.step()
            if it % 2:
                ta.step()
            with t.no_grad():
                logstd.clamp_(-4, 0.1)
                for p, b in zip(q, qt, strict=True):
                    for h in (0, 2 * n):
                        b[h : h + n].lerp_(p[h : h + n], 0.025)
                        if it % 2:
                            b[h + n : h + 2 * n].lerp_(p[h + n : h + 2 * n], 0.05)
                if it % 2:
                    target.lerp_(td, 0.05)
    return t.cat([sac, td]).detach(), t.stack(scores, 1)
