"""One round only. Independent batched MLPs, common paths across arms."""

import torch as t, math, json, time, sys, copy, csv, hashlib
from pathlib import Path

D = "cuda"
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32 = True
r = int(sys.argv[1])
out = Path(f"r{r:02}")
if r > 1:
    prev = json.loads(Path(f"r{r - 1:02}/review.json").read_text())
    assert prev["next"] == sys.argv[2]
out.mkdir()
cfg = json.loads(sys.argv[2])
(out / "plan.json").write_text(sys.argv[2])
(out / "source.txt").write_text(hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
S = cfg.get("seeds", 4)
K = S * 4
H = 4
B = 1024
N = 147
F = 7


def rand(n):
    return t.randn(S, n, 1, device=D).repeat(4, 1, 1)


def uni(n):
    return t.rand(S, n, 1, device=D).repeat(4, 1, 1)


def arms(vals):
    return t.tensor(vals, device=D).repeat_interleave(S)[:, None, None]


treat = arms([0.0, 0.0, 1.0, 1.0])
lr = arms([0.0007, 0.002, 0.0007, 0.002])


class Net(t.nn.Module):
    def __init__(self, f):
        super().__init__()
        self.p = t.nn.ParameterList()
        for i, j in [(f, 32), (32, 32), (32, 1)]:
            self.p.extend(
                [
                    t.nn.Parameter(
                        (t.randn(S, i, j, device=D) * math.sqrt(1.6 / i)).repeat(
                            4, 1, 1
                        )
                    ),
                    t.nn.Parameter(t.zeros(K, 1, j, device=D)),
                ]
            )

    def forward(self, x):
        for i in (0, 2, 4):
            x = t.bmm(x, self.p[i]) + self.p[i + 1]
            if i < 4:
                x = t.nn.functional.silu(x)
        return x


class Adam:
    def __init__(self, *nets):
        self.p = [p for net in nets for p in net.parameters()]
        self.m = [t.zeros_like(p) for p in self.p]
        self.v = [t.zeros_like(p) for p in self.p]
        self.i = 0

    def step(self, loss):
        self.i += 1
        gs = t.autograd.grad(loss, self.p)
        with t.no_grad():
            for p, m, v, g in zip(self.p, self.m, self.v, gs):
                m.lerp_(g, 0.1)
                v.lerp_(g.square(), 0.001)
                p.sub_(
                    lr
                    * (math.sqrt(1 - 0.999**self.i) / (1 - 0.9**self.i))
                    * m
                    / (v.sqrt() + 1e-8)
                )


def act(x, det=False):
    mu = pi(x)
    if det:
        return mu.tanh()
    logstd = (mu * 0 - 0.65) if alg == "ppo" else log_sigma(x).clamp(-3, 1) - 0.6
    e = rand(mu.shape[1])
    z = mu + e * logstd.exp()
    a = z.tanh()
    return a, (-0.5 * e.square() - logstd - (1 - a.square() + 1e-6).log())


def q(net, x, a):
    return net(t.cat((x, a), 2))


@t.no_grad()
def rollout(n, task, rule=None):
    x = 0.4 * rand(n)
    v = rand(n)
    prev = x * 0
    data = []
    cost = 0
    total = 0
    lag = uni(n) < cfg.get("lag", 0) if task == "mix" else None
    for j in range(H):
        # k is hidden, warning partially predicts delivery quality
        w = uni(n)
        price = 0.09 + 0.28 * uni(n)
        if task == "mix":
            w = w * (1 - treat * cfg.get("shift", 0) * uni(n))
        if task == "delay":
            w = w * 0.35
        if task == "shock":
            w = w * 0.8
        state = t.cat([x, x.abs(), v, v.abs(), w, price, prev], 2)
        lp = None
        if rule is None:
            if alg == "td3":
                a = (act(state, True) + 0.2 * rand(n)).clamp(-1, 1)
                lp = a * 0
            else:
                a, lp = act(state)
        elif rule == "net":
            a = act(state, True)
        else:
            a = rule(state) * 2 - 1
        u = (1 + a) * 0.5
        k = 1.0 + (task == "shock") * (j >= 2) * 1.2
        sig = (0.12 + 0.48 * v.abs()) * k
        rho = 0.2 + 0.8 * w
        if task == "reverse":
            rho = 1.2 - rho
        if task == "delay":
            rho = rho * 0.4
        if task == "mix" and cfg.get("robust", 0):
            domain = uni(n)
            rho = t.where(domain < cfg["robust"], 1.2 - rho, rho)
            sig = t.where(domain > 1 - cfg["robust"], sig * 1.8, sig)
        shock = rand(n)
        reading = rho * shock + (1 - rho.square()).clamp_min(0).sqrt() * rand(n)
        if task == "inventory":
            # Persistent stock imbalance, limited replenishment and asymmetric shortfall
            x = 0.85 * x + 0.12 - 0.45 * sig * shock.abs()
            x = x.clamp(-4, 4)
        x = (
            (0.92 if task == "inertia" else 0.65) * x
            + sig
            * (
                shock
                - (
                    t.where(lag, prev, u)
                    if task == "mix"
                    else (prev if task == "lag1" else u)
                )
                * reading
            )
        ).clamp(-4, 4)
        v = 0.7 * v + 0.65 * rand(n)
        prev = u
        loss = x.square() + price * u
        if task == "inventory":
            loss = loss + 0.75 * (-x).relu().square()
        cost = cost + price * u
        total = total - loss
        data.append((state, a, -loss, lp))
    return data, total, cost


def mean(z):
    return z.mean((1, 2)).sum()


def decision(x, action):
    if not cfg.get("aux", 0):
        return 0
    h = x[:, :, 2:3].square().clamp(max=6)
    w = x[:, :, 4:5]
    b = beta[:, 5:, 0:1].transpose(1, 2)
    linear = (
        b[:, :, :1]
        + b[:, :, 1:2] * h
        + b[:, :, 2:3] * w
        + b[:, :, 3:4] * h * w
        + x[:, :, 5:6]
    )
    curvature = b[:, :, 4:5] + b[:, :, 5:6] * h
    target = (-0.5 * linear / curvature.clamp_min(0.01)).clamp(0, 1)
    gap = action * 0.5 + 0.5 - target
    regret = gap * (linear + curvature * (gap + 2 * target))
    return cfg["aux"] * mean(
        treat * (curvature > 0.01) * regret.clamp(0, 1) / (1 + err)
    )


def optimize(data, idx):
    x, a, re, lp = [t.cat(z, 1) for z in zip(*data)]
    loss = -re
    rew = re - treat * cfg["risk"] * (loss - cfg["cut"]).relu()
    # Cross-batch model of the part of realized cost attributable to effort.
    if cfg.get("blend", 0):
        global beta, err
        v2 = x[:, :, 2:3].square().clamp(max=6)
        u = (a + 1) * 0.5
        f = t.cat(
            [t.ones_like(u), x[:, :, 0:1].square(), v2, x[:, :, 4:5], x[:, :, 3:4]], 2
        )
        g = t.cat(
            [
                u,
                u * v2,
                u * x[:, :, 4:5],
                u * v2 * x[:, :, 4:5],
                u.square(),
                u.square() * v2,
            ],
            2,
        )
        z = t.cat([f, g], 2)
        fee = u * x[:, :, 5:6]
        if idx:
            estimate = z @ beta + fee
            # Attenuate pooling when past prediction errors were high
            weight = cfg["blend"] / (1 + cfg.get("guard", 0) * err)
            rew = rew + treat * weight * (loss - estimate).clamp(
                -cfg.get("cap", 4), cfg.get("cap", 4)
            )
        if idx:
            err = 0.9 * err + 0.1 * (estimate - loss).abs().mean(1, True)
        else:
            err = t.ones_like(loss[:, :1])
        zz = z.transpose(1, 2)
        now = t.linalg.solve(
            zz @ z + cfg.get("ridge", 12) * t.eye(z.size(2), device=D),
            zz @ (loss - fee),
        )
        beta = now if not idx else beta.lerp(now, 0.15)
    mask = t.ones_like(rew)
    mask[:, -B:] = 0
    xp = x.roll(-B, 1)
    if alg == "ppo":
        with t.no_grad():
            v = qa(x)
            delta = rew + 0.97 * mask * v.roll(-B, 1) - v
            g = 0
            adv = []
            for d in reversed(delta.chunk(H, 1)):
                g = d + 0.97 * 0.95 * g
                adv.insert(0, g)
            adv = t.cat(adv, 1)
            target = v + adv
            adv = (adv - adv.mean(1, True)) / (adv.std(1, keepdim=True) + 1e-6)
        for _ in range(3):
            logp = (
                -0.5
                * (
                    (a.clamp(-0.999999, 0.999999).atanh() - pi(x)) * math.exp(0.65)
                ).square()
                + 0.65
                - (1 - a.square() + 1e-6).log()
            )
            ratio = (logp - lp).exp()
            op.step(
                -mean(t.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv))
                + decision(x, act(x, True))
            )
            oq.step(mean((qa(x) - target).square()))
        return
    buffer[:, idx % 16] = t.cat([x, a, rew, mask, xp], 2)
    for h in range(4):
        indices = t.randint(min(idx + 1, 16) * H * B, (S, 2048), device=D).repeat(4, 1)
        batch = buffer.flatten(1, 2)[t.arange(K, device=D)[:, None], indices]
        xx, aa, rr, mm, yy = batch.split([F, 1, 1, 1, F], 2)
        with t.no_grad():
            if alg == "sac":
                ac, entropy = act(yy)
            else:
                ac = (pt(yy).tanh() + (0.2 * rand(aa.shape[1])).clamp(-0.5, 0.5)).clamp(
                    -1, 1
                )
                entropy = 0
            target = rr + 0.97 * mm * (
                t.minimum(q(ta, yy, ac), q(tb, yy, ac)) - 0.04 * entropy
            )
        oq.step(
            mean((q(qa, xx, aa) - target).square() + (q(qb, xx, aa) - target).square())
        )
        if alg == "td3" and h % 2 == 0:
            continue
        if alg == "sac":
            ac, entropy = act(xx)
            op.step(
                mean(0.04 * entropy - t.minimum(q(qa, xx, ac), q(qb, xx, ac)))
                + decision(xx, act(xx, True))
            )
        else:
            op.step(-mean(q(qa, xx, act(xx, True))) + decision(xx, act(xx, True)))
        with t.no_grad():
            for targetnet, net in [(ta, qa), (tb, qb), (pt, pi)]:
                for p, b in zip(targetnet.parameters(), net.parameters()):
                    p.lerp_(b, 0.025)


def stats(ret, cost):
    return t.stack(
        (
            ret.mean(1),
            ret.topk(ret.shape[1] // 10, 1, largest=False).values.mean(1),
            cost.mean(1),
        ),
        2,
    ).squeeze(1)


for ai, alg in enumerate(cfg.get("algs", ["ppo", "sac", "td3"])):
    seed = 830000 + r * 100 + ["ppo", "sac", "td3"].index(alg)
    t.manual_seed(seed)
    start = time.time()
    pi = Net(F)
    log_sigma = Net(F)
    qa = Net(F + (alg != "ppo"))
    qb = Net(F + 1)
    ta, tb, pt = map(copy.deepcopy, (qa, qb, pi))
    op = Adam(pi, log_sigma) if alg == "sac" else Adam(pi)
    oq = Adam(qa) if alg == "ppo" else Adam(qa, qb)
    buffer = t.empty(K, 16, H * B, 2 * F + 3, device=D)
    trace = []
    for i in range(N):
        data, y, c = rollout(B, "mix")
        optimize(data, i)
        if i % 20 == 0 or i == N - 1:
            trace.append([i, stats(y, c).cpu().tolist()])
    t.cuda.synchronize()
    elapsed = time.time() - start
    rows = {}
    for j, task in enumerate(
        ["valid", "source", "shock", "delay", "reverse", "lag1", "inertia", "inventory"]
    ):
        t.manual_seed(seed + 1000000 + j * 10000)
        _, y, c = rollout(4000, task, "net")
        rows[task] = stats(y, c).cpu().tolist()
    assert all(math.isfinite(v) for a in rows.values() for b in a for v in b)
    # Structural reference given nominal variance and correlation, with two validation choices
    ref = {}

    def oracle(z):
        vol = (0.12 + 0.48 * z[:, :, 3:4]).square()
        return (
            0.2
            + 0.8 * z[:, :, 4:5]
            - arms([0.32, 0.50, 0.32, 0.50]) * z[:, :, 5:6] / vol
        ).clamp(0, 1)

    for j, task in enumerate(rows):
        t.manual_seed(seed + 1000000 + j * 10000)
        _, y, c = rollout(4000, task, oracle)
        ref[task] = stats(y, c).cpu().tolist()
    t.save(pi.state_dict(), out / (alg + ".pt"))
    (out / (alg + ".json")).write_text(
        json.dumps(
            dict(
                seed=seed,
                seconds=elapsed,
                steps=N * B * H,
                trace=trace,
                eval=rows,
                ref=ref,
                updates=op.i,
            )
        )
    )
    print(alg, round(elapsed, 2), flush=True)
