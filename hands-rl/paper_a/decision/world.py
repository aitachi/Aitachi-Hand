"""Six independent synthetic two-state control laws, not Gym replicas."""

import torch as t

TASKS = [
    "brake",
    "stock",
    "sense",
    "swing",
    "heat",
    "relay",
    "pendulum",
    "harvest",
    "queue",
]


def transition(task, x, v, a, noise, shift=0.0, fee=0.04):
    # x and v encode task-specific observable variables. No future signal is observed.
    x, v, a = t.broadcast_tensors(x, v, a)
    s = shift
    w = noise
    if task == "pendulum":
        # Gymnasium Pendulum-v1 equation, theta/pi and omega/8.
        # Binary torque +/-2. Short finite-horizon variant with synthetic resets.
        th = x * t.pi
        vel = 8 * v
        omega = (vel + 0.05 * (15 * t.sin(th) + 6 * a)).clamp(-8, 8)
        next_x = ((th + 0.05 * omega + t.pi) % (2 * t.pi) - t.pi) / t.pi
        return next_x, omega / 8, -(th.square() + 0.1 * vel.square() + 0.004)
    if task == "brake":
        u = (0.84 - 0.13 * s) * v + (0.32 + 0.05 * s) * a - 0.17 * x + 0.07 * w
        y = x + 0.29 * u
        cost = y.square() + 0.12 * u.square()
    elif task == "stock":
        # stock vs stochastic demand trend, low or high replenishment
        u = 0.79 * v + (0.25 + 0.09 * s) * w
        y = 0.94 * x + 0.31 * a - 0.23 * v - 0.12 * w
        cost = 0.4 * y.relu() + (0.9 + 0.3 * s) * (-y).relu() + 0.04 * (a + 1)
    elif task == "sense":
        # Buy a more precise observation of zero-mean drift for this step.
        # A fixed feedback loop cancels the estimate, residual uncertainty remains.
        read = (a + 1) / 2
        sigma = (0.07 + (0.26 + 0.12 * s) * v.abs()) * (1 - 0.8 * read)
        u = 0.75 * v + 0.19 * w[..., 1]
        y = 0.84 * x + sigma * w[..., 0]
        cost = y.square() + fee * read
    elif task == "swing":
        u = (0.87 - 0.08 * s) * v + 0.22 * t.sin(3 * x) + 0.26 * a + 0.055 * w
        y = (x + 0.30 * u + 1).remainder(2) - 1
        cost = 1 - t.cos(t.pi * y) + 0.07 * u.square()
    elif task == "heat":
        # heater affects stored heat before room temperature
        u = 0.66 * v + 0.31 * a + 0.04 * w
        y = 0.85 * x + 0.23 * u - (0.06 + 0.05 * s) + 0.08 * w
        cost = y.abs() + 0.1 * (a + 1) + 0.45 * (y - 0.4).relu()
    elif task == "harvest":
        # Biomass deviation and environmental driver. Positive action harvests.
        u = 0.62 * v + 0.26 * w
        biomass = (x + 1.5) / 3
        take = 0.13 * (a + 1) * biomass
        y = x + (0.65 + 0.28 * v) * biomass * (1 - biomass) - take
        cost = 0.7 * (-y - 0.25).relu() + 0.05 * y * y - take
    elif task == "queue":
        # Backlog in centered units with fluctuating arrivals and two service rates.
        u = 0.55 * v + 0.32 * w
        y = (x + 0.17 * t.tanh(3 * v) - 0.19 * a + 0.12 * w).clamp_min(-1)
        cost = 0.16 * (y + 1).square() + 0.11 * (a + 1) + 0.6 * (y - 0.85).relu()
    elif task == "relay":
        u = 0.69 * v + 0.22 * a - 0.18 * x.sign() + 0.12 * w
        y = 0.96 * x + 0.38 * u + 0.14 * a * (x > 0).float()
        cost = (y - 0.30).abs() + 0.23 * u.square() + 0.14 * (a * v < 0).float()
    else:
        raise ValueError(task)
    return y.clamp(-1.5, 1.5), u.clamp(-1.5, 1.5), -cost


def features(x, v):
    return t.stack(
        [
            t.ones_like(x),
            x,
            v,
            x * v,
            x * x,
            v * v,
            x**3,
            v**3,
            x * x * v,
            v * v * x,
            x.abs(),
            v.abs(),
            t.sin(3 * x),
            t.cos(3 * x),
            t.tanh(7 * x),
            t.tanh(7 * v),
        ],
        -1,
    )
