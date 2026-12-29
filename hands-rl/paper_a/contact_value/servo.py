"""Normalized 1D drive, switchable compliance and contact. No hidden plant data in gate inputs."""

import torch as t

NAMES = [
    "soft",
    "spring",
    "jaw",
    "rail",
    "brake",
    "buffer",
    "hard",
    "asymmetric",
    "payload",
]
# mass, dissipation, spring, contact clearance, stiffness, negative-side multiplier, new mass ratio, new damping, nonlinear stiffness
TABLE = [
    [1, 0.45, 0.1, 0.56, 9, 1, 1.35, 0.3, 0.1],
    [1.2, 0.22, 1.5, 0.45, 16, 0.8, 0.75, 0.1, 0.6],
    [0.8, 0.38, 0.7, 0.34, 28, 1, 1.65, 0.5, 0.3],
    [1.1, 0.19, 0.4, 0.29, 34, 0.5, 0.68, 0.7, 0.1],
    [0.92, 0.25, 0.3, 0.48, 21, 0.6, 1.6, 0.8, 0.32],
    [1.25, 0.24, 1.1, 0.32, 38, 1, 0.6, 0.35, 0.54],
    [0.96, 0.21, 0.85, 0.25, 52, 1, 1.7, 0.4, 0.15],
    [0.77, 0.32, 0.26, 0.36, 41, 0.08, 0.72, 1.2, 0.85],
    [1.52, 0.14, 1.32, 0.42, 24, 0.45, 2.0, 0.05, 1.12],
]


def init(task, n):
    shape = (len(task), n)
    k = t.tensor(TABLE)[task].T[:, :, None].expand(-1, -1, n).clone()
    k[0] *= 0.8 + 0.4 * t.rand(shape)
    k[3] *= 0.82 + 0.36 * t.rand(shape)
    # Static, early change, unobservable future change.
    switch = t.randint(0, 3, shape)
    when = t.where(switch == 0, 99, t.where(switch == 1, 11, 18))
    return t.rand(shape) * 1.8 - 0.9, t.rand(shape) * 2 - 1, (*k.unbind(), when)


def step(x, v, u, k, i):
    m, d, s, b, l, r, ratio, brake, c, when = k
    changed = when <= i
    wall = b * t.where(changed, 0.74, 1.0)
    contact = (
        l * ((x - wall).relu() - r * (-wall - x).relu()) * t.where(changed, 1.4, 1.0)
    )
    force = 3 * u.clamp(-1, 1) - (d + changed * brake) * v - s * x - c * x**3 - contact
    v = (v + 0.08 * force / (m * t.where(changed, ratio, 1.0))).clamp(-4, 4)
    return (x + 0.08 * v).clamp(-3, 3), v, contact


def phi(x, v):
    return t.stack([x, v, x * x.abs(), v * v.abs()], -1)


def mean(w, x, v):
    return (phi(x, v) * w[:, None, :]).sum(-1).tanh()


@t.no_grad()
def paired(task, w, n):
    x, v, k = init(task, n)
    a = 0.64 * t.rand_like(x) - 0.32
    m = a + 0.05 * t.randn_like(x)
    h = []
    hits = t.zeros_like(x, dtype=t.bool)
    for j in range(16):
        u = mean(w, x, v)
        x1, v1, load = step(x, v, u - m + a, k, j)
        hits |= load.abs() > 0
        h.append(t.stack([x, v, u, (v1 - v) / 0.08, load + 0.08 * t.randn_like(x)], -1))
        x, v = x1, v1
    b = (t.where(t.rand_like(x) < 0.45, -a, a) + 0.07 * t.randn_like(x)).clamp(
        -0.4, 0.4
    )
    z = b + 0.18 * t.randn_like(x)
    sensor = (b + 0.045 * t.randn_like(x)).clamp(-0.4, 0.4)
    pilot = (0.55 * z).clamp(-0.4, 0.4)
    ages = t.arange(5)[:, None, None, None] * 4
    X = x.expand(5, 3, -1, -1)
    V = v.expand_as(X)
    before = t.stack([pilot, pilot, m.clamp(-0.4, 0.4)])
    after = t.stack([pilot, sensor, sensor])
    for j in range(16):
        correction = t.where(j >= ages, after, before)
        X, V, _ = step(X, V, mean(w, X, V) + b - correction, k, j + 16)
    energy = X.square() + 0.18 * V.square()
    y = (-energy / 0.06).exp()
    assert t.equal(y[4, 0], y[4, 1]) and t.equal(y[0, 1], y[0, 2])
    assert t.equal(y[:, 0], y[0, 0].expand_as(y[:, 0]))
    return {
        "history": t.stack(h, -2),
        "state": t.stack([m, z, x, v], -1),
        "hit": hits,
        "when": k[-1].byte(),
        "y": y.permute(2, 0, 3, 1),
        "ok": (energy < 0.04).permute(2, 0, 3, 1),
    }
