"""Vectorized single-axis servo models. Independent PPO parameter rows."""

import sys

import numpy as np
import torch as t
from torch import stack as S

SOURCE = ["slide", "pendulum", "elastic", "rotor"]
TARGET = ["payload", "stop", "winch"]
N = 256
HORIZON = 32


def step(x, v, u, k):
    # k is used by the simulator only. Precompute a vectorized force law.
    m, d, g, s, c, f, limit = k
    force = 3 * u - d * v - g * x.sin() - s * x - c * x**3 - f * t.tanh(v * 8)
    force -= limit * (x - x.clamp(-0.38, 0.38))
    v = (v + 0.08 * force / m).clamp(-4, 4)
    return (x + 0.08 * v).clamp(-3, 3), v


def params(task, shape):
    table = [
        [1, 0.55, 0, 0, 0, 0.06, 0],
        [0.85, 0.17, 2.5, 0, 0, 0, 0],
        [1.2, 0.34, 0, 1.3, 0.55, 0, 0],
        [0.68, 0.15, 0, 0, 0, 0.32, 0],
        [1.6, 0.21, 1, 0, 0, 0.05, 0],
        [0.95, 0.28, 0, 0.85, 0.12, 0, 30],
        [1.08, 0.44, 0, 0.16, 1.1, 0.27, 0],
    ]
    p = t.tensor(table)[task].T[:, :, None].expand(-1, -1, shape[1]).clone()
    p[0] *= 0.8 + 0.4 * t.rand(shape)
    return p.unbind(0)


def phi(x, v):
    return S([x, v, x.abs() * x, v.abs() * v], -1)


def mean(w, x, v):
    return (phi(x, v) * w[:, None, :]).sum(-1).tanh()


def start(shape):
    return 2 * t.rand(shape) - 1, t.rand(shape) - 0.5


def train(task, epochs=32):
    shape = (len(task), N)
    w = t.zeros(len(task), 4, requires_grad=True)
    b = t.zeros(len(task), 5, requires_grad=True)
    opt = t.optim.Adam([w, b], lr=0.035)
    progress = []
    for epoch in range(epochs):
        with t.no_grad():
            x, v = start(shape)
            k = params(task, shape)
            obs = []
            actions = []
            old = []
            rewards = []
            for _ in range(HORIZON):
                obs.append(phi(x, v))
                mu = mean(w, x, v)
                a = mu + t.randn(shape) * 0.23
                actions.append(a)
                old.append(mu)
                x, v = step(x, v, a.clamp(-1, 1), k)
                rewards.append(-x.square() - 0.12 * v.square() - 0.015 * a.square())
            progress.append(S(rewards).mean((0, 2)))
            R = t.zeros_like(x)
            returns = []
            for reward in rewards[::-1]:
                R = reward + 0.95 * R
                returns.append(R)
            y = S(returns[::-1])
            z = S(obs)
            action = S(actions)
            m = S(old)
            vf = t.cat([z.abs(), t.ones_like(z[..., :1])], -1)
            advantage = y - (vf * b[None, :, None, :]).sum(-1)
            advantage = (advantage - advantage.mean((0, 2), keepdim=True)) / (
                advantage.std((0, 2), keepdim=True) + 1e-6
            )
        for _ in range(4):
            mu = (z * w[None, :, None, :]).sum(-1).tanh()
            logratio = ((action - m) ** 2 - (action - mu) ** 2) / (0.23**2 * 2)
            ratio = logratio.clamp(-15, 15).exp()
            gain = t.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            value = (vf * b[None, :, None, :]).sum(-1)
            loss = (-gain + 0.1 * (value - y).square()).mean((0, 2)).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return w.detach(), S(progress).T


@t.no_grad()
def replay(task, w, shift=False):
    # share the same state and random shocks across ages and decisions
    shape = (len(task), 192)
    x, v = start(shape)
    k = params(task, shape)
    a = (t.rand(shape) * 2 - 1) * 0.32
    m = a + 0.05 * t.randn(shape)
    history = []
    for _ in range(16):
        ctrl = mean(w, x, v)
        history.append(S([ctrl, x, v], -1))
        x, v = step(x, v, (ctrl - m + a).clamp(-1, 1), k)
    logs = S(history, -2)
    dv = t.diff(t.cat([logs[..., 2], v[..., None]], -1), dim=-1) / 0.08
    logs = logs - logs.mean(-2, keepdim=True)
    gram = logs.transpose(-1, -2) @ logs
    coeff = t.linalg.solve(
        gram + 0.003 * t.eye(3), logs.transpose(-1, -2) @ dv[..., None]
    ).squeeze(-1)

    b = t.where(t.rand(shape) < 0.45, -a, a) + t.randn(shape) * 0.07
    b = b.clamp(-0.4, 0.4)
    if shift:
        b = t.rand(shape) * 0.8 - 0.4
    z = b + 0.18 * t.randn(shape)
    sensor = b + (0.09 if shift else 0.045) * t.randn(shape)
    fallback = (z * 0.55).clamp(-0.4, 0.4)
    ages = t.tensor([0, 4, 8, 12, 16])[:, None, None, None]
    # bypass, buy, naive use of previous packet while waiting, no compensation
    xs = x.expand(5, 4, -1, -1)
    vs = v.expand_as(xs)
    for j in range(16):
        before = S([fallback, fallback, m, t.zeros_like(m)])
        after = S([fallback, sensor, sensor, t.zeros_like(m)])
        correction = t.where(j >= ages, after, before).clamp(-0.4, 0.4)
        u = (mean(w, xs, vs) + b - correction).clamp(-1, 1)
        xs, vs = step(xs, vs, u, k)
    e = xs**2 + 0.18 * vs**2
    utility = t.exp(-e / 0.06)
    success = e < 0.04
    assert t.equal(utility[-1, 0], utility[-1, 1])
    assert t.equal(utility[0, 1], utility[0, 2])
    assert t.equal(utility[0, 0], utility[-1, 0])
    return (
        t.cat([S([m, z, x, v, mean(w, x, v)], -1), coeff], -1),
        utility.permute(2, 0, 3, 1),
        success.permute(2, 0, 3, 1),
    )


def main(r, block, out):
    assert 1 <= r <= 20 and block in ["fit", "dev", "audit", "replica"]
    final = block in ("audit", "replica")
    train_seed = {"fit": 4100, "dev": 4200, "audit": 4300, "replica": 4400}[block]
    # A stream per batch. Parameter rows have disjoint draws and no shared gradient.
    t.manual_seed(train_seed)
    n = 24 if final else 12
    task = t.arange(4, 7) if block == "audit" else t.arange(4)
    task = task.repeat_interleave(n)
    w, curve = train(task)
    t.manual_seed(train_seed * 100 + (r if block == "fit" else 0))
    data = {"w": w, "curve": curve, "task": task}
    for tag, change in [("", False), ("shift", True)]:
        x, y, s = replay(task, w, change)
        data.update({tag + "x": x, tag + "y": y, tag + "success": s})
    arrays = {k: v.cpu().numpy() for k, v in data.items()}
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(
        out,
        **arrays,
        iteration=r,
        block=block,
        torch=str(t.__version__),
        gpu=t.cuda.get_device_name(),
    )
    print(block, r, arrays["curve"][:, [0, -1]].mean(0), flush=True)


if __name__ == "__main__":
    t.set_default_device("cuda")
    t.cuda.set_per_process_memory_fraction(0.22)
    main(int(sys.argv[1]), *sys.argv[2:])
