"""Implementation and archived-contrast checks. Run with CUDA."""

import numpy as np
import pandas as pd
import torch as t
import train as tr


def legacy():
    old = pd.read_csv("../paper_a/evidence/seeds.csv").pivot(
        index="seed", columns="arm", values="score"
    )
    delta = (old.adaptive - old.matched).values
    bounds = np.quantile(
        np.random.default_rng(155).choice(delta, (30000, len(delta))).mean(1),
        [0.025, 0.975],
    )
    np.testing.assert_allclose(
        [delta.mean(), *bounds],
        [-0.00051573471, -0.00117147907, 0.00010130251],
        atol=1e-9,
    )
    print("A155", delta.mean(), bounds)


def bandit():
    p = 0.1
    a = np.array([0.0, 1.0])
    for b in [p, 1 - p]:
        g = (a - p) * (a - b)
        print(
            "binary",
            b,
            "risk",
            np.dot([1 - p, p], (a - b) ** 2),
            "gradient",
            g,
            "mean",
            np.dot([1 - p, p], g),
        )
        assert abs(np.dot([1 - p, p], g) - 0.09) < 1e-12


def checks():
    t.manual_seed(271)
    state = tr.init([10])
    w = state[0]
    w.uniform_(-0.05, 0.05)
    arm = t.arange(8, device="cuda").repeat(3)
    for task in tr.TASKS:
        panel = tr.random_panel(task, [10], 0, 128, 0)
        z, e, r = tr.rollout(task, w, panel)
        assert t.equal(
            r.mean(-1).view(3, 1, 8, 128), tr.rollout(task, w, panel, False, False)
        )
        if task == "pendulum":
            angle = panel[0][0, 0].cpu().numpy().astype(float) * np.pi
            speed = panel[0][1, 0].cpu().numpy().astype(float)
            for i in range(6):
                c = np.cos(angle)
                s = np.sin(angle)
                q = speed / 8
                x = np.array(
                    [np.ones_like(q), c, s, q, c * q, s * q, s * c, q * abs(q)]
                ).T
                action = 2 * np.tanh(
                    x @ w[0, 0, 0].cpu().numpy() + tr.SIG * panel[1][i, 0].cpu().numpy()
                )
                np.testing.assert_allclose(
                    r[0, :, i].cpu(),
                    -(angle**2 + 0.1 * speed**2 + 0.001 * action**2) / 10,
                    atol=1e-5,
                )
                speed = np.clip(speed + 0.05 * (15 * s + 3 * action), -8, 8)
                angle = (angle + 0.05 * speed + np.pi) % (2 * np.pi) - np.pi
        adv, diag = tr.critic(z, e, r, arm)
        for i in range(4):
            sl = slice(32 * i, 32 * i + 32)
            rr = r.clone()
            rr[:, sl] += 1
            ee = e.clone()
            ee[:, sl] *= -2
            other = tr.critic(z, ee, rr, arm)[0]
            t.testing.assert_close(
                (other - adv)[:, sl],
                t.arange(64, 0, -1, device="cuda", dtype=t.float32).expand(24, 32, -1),
                rtol=1e-5,
                atol=2e-5,
            )
        (new, _, _), kl = tr.update(state, z, e, adv, 0)
        assert kl[-8:].max() < 0.01001
        for j in range(2):
            p = w[j].clone().requires_grad_()
            opt = t.optim.Adam([p], lr=[0.014, 0.04][j], eps=1e-6)
            sl = slice(8 * j, 8 * j + 8)
            for _ in range([4, 1][j]):
                h = (z[sl] * (p - w[j]).view(8, 1, 1, 8)).sum(-1) / tr.SIG
                ratio = (h * (e[sl] - 0.5 * h)).exp()
                loss = (
                    -t.minimum(ratio * adv[sl], ratio.clamp(0.8, 1.2) * adv[sl])
                    .mean((1, 2))
                    .sum()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            t.testing.assert_close(p, new[j], rtol=1e-4, atol=2e-5)
        print(task, "fold isolation, PPO/A2C autograd, TRPO KL, replay passed")


if __name__ == "__main__":
    legacy()
    bandit()
    checks()
