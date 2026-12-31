"""Unit tests, no policy selection or training."""

from pathlib import Path
import sys
import numpy as np
import torch
from world import transition, TASKS

t = torch
t.manual_seed(8723)
t.set_num_threads(1)
code = Path("deep.py").read_text()
exec(code[code.index("class Project") : code.index("arm = sys.argv")])
adapter = Project()
for d in [3, 11]:
    X = t.randn(128, d, dtype=t.float64)
    adapter.capture(None, [X])
    y = t.randn(128, dtype=t.float64, requires_grad=True)
    loss = adapter.mse_loss(y, t.zeros_like(y))
    f = (X - X.mean(0)) / X.std(0, unbiased=False).clamp_min(1e-4)
    f = t.cat([t.ones_like(f[:, :1]), f], 1)
    R = (
        t.eye(len(f))
        - 0.65 * f @ t.linalg.inv(f.T @ f + 0.05 * len(f) * t.eye(d + 1)) @ f.T
    )
    assert t.linalg.eigvalsh(R).min() > 0.34999
    assert t.allclose(loss, (y @ R @ y) / 128)
    assert t.allclose(t.autograd.grad(loss, y)[0], 2 * R @ y / 128)
print("PASS residual loss, gradient, positive definiteness")
for name in TASKS:
    x = t.zeros(2, 4, 1)
    a = t.ones(2, 4, 10)
    w = t.zeros(2, 4, 1, 2) if name == "sense" else x
    states = transition(name, x, x, a, w)
    assert all(z.shape == a.shape and z.isfinite().all() for z in states)
    if name == "sense":
        assert t.allclose(states[2], -0.04 * a)
        assert t.allclose(transition(name, x, x, -a, w)[2], 0 * a)
print("PASS world dimensions and paid sensing cost")
if "--gym" in sys.argv:
    import gymnasium as gym

    sim = gym.make("Pendulum-v1").unwrapped
    rng = np.random.default_rng(1242)
    for x, v, a in zip(
        rng.uniform(-1, 1, 300), rng.uniform(-1, 1, 300), rng.choice([-1, 1], 300)
    ):
        sim.state = np.array([x * np.pi, 8 * v])
        ob, r, *_ = sim.step(np.array([2 * a]))
        y, u, re = transition("pendulum", t.tensor(x), t.tensor(v), t.tensor(a), 0)
        assert np.allclose(
            [np.cos(y * np.pi), np.sin(y * np.pi), 8 * u, re], [*ob, r], atol=1e-6
        )
    print("PASS 300 exact one-step comparisons", gym.__version__)
