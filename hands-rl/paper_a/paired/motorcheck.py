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
            if cross:
                # split entire trajectories, including all times, into two folds
                u = (
                    vf.view(3 * n, 32, 2, width // 2, 5)
                    .transpose(1, 2)
                    .reshape(3 * n, 2, -1, 5)
                )
                targets = (
                    y.view(3 * n, 32, 2, width // 2)
                    .transpose(1, 2)
                    .reshape(3 * n, 2, -1, 1)
                )
                proj = u.transpose(-1, -2)
                theta = t.linalg.solve(proj @ u + 1.0 * t.eye(5), proj @ targets)
                if cross == 3:
                    theta = t.linalg.solve(
                        (proj @ u).sum(1, keepdim=True) + 2 * t.eye(5),
                        (proj @ targets).sum(1, keepdim=True),
                    )
                pred = (
                    (u @ (theta.flip(1) if cross == 1 else theta))
                    .view(3 * n, 2, 32, width // 2)
                    .transpose(1, 2)
                    .reshape_as(y)
                )
                adv = y - pred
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


if __name__ == "__main__":
    import numpy as np
    from world8 import simulate

    t.set_default_device("cuda")
    task = t.arange(6, 9).repeat(12)
    import sys

    for variant in map(int, sys.argv[1:] or range(4)):
        t.manual_seed(4810000)
        w, h, k = on_policy(task, 128, 96, variant)
        bank = (task.repeat(3), t.arange(3).repeat_interleave(36), w)
        rows = []
        for d in range(4):
            z = simulate(bank, 2048, 4810100 + d, 0.14, d * 4)
            rows.append(
                t.stack(
                    [z[key][:, 4].view(3, 12, 3, 2048).mean(3) for key in ["y", "ok"]]
                )
            )
        np.savez_compressed(
            f"runs/motor{variant}.npz",
            w=w.cpu().numpy(),
            hist=h.cpu().numpy(),
            kl=k.cpu().numpy(),
            early=t.stack(rows).cpu().numpy(),
        )
