"""Finite horizon critic study. One CLI invocation runs one named stage only."""

import argparse, csv, json, time
from pathlib import Path
import torch as t
import numpy as np

TASKS = ["pendulum", "cart", "servo"]
ALG = ["ppo", "a2c", "trpo"]
ARMS = ["mse", "score", "trajectory", "mid", "variance", "shrink", "direction", "veto"]
H = 64
B = 128
SIG = 0.45
D = 8
STAGES = {
    "pilot": (1100, 3),
    "tune": (2100, 6),
    "test": (3100, 24),
    "shift": (4100, 24),
}
device = "cuda"


def dot(x, y):
    return (x * y).sum(-1)


def random_panel(task, ids, idx, width, stream):
    # Counter addresses are independent of batch grouping and method.
    def draw(s):
        g = t.Generator(device=device).manual_seed(
            s * 1000000 + TASKS.index(task) * 100000 + idx * 10 + stream
        )
        return (
            2 * t.rand(6, width, generator=g, device=device) - 1,
            t.randn(H, width, device=device, generator=g),
        )

    u, e = zip(*(draw(s) for s in ids))
    return t.stack(u, 1), t.stack(e, 1)


def rollout(task, w, panel, shift=False, record=True):
    # w: algorithm x seed x arm x coefficient
    init, noise = panel

    def expand(x):
        return x[None, :, None, :].expand(*w.shape[:-1], -1).flatten(0, 2)

    x, v, a, o, m, b = map(expand, init)
    one = t.ones_like(x)
    weight = w.reshape(-1, D, 1)
    if task == "pendulum":
        x = x * t.pi
    if task == "cart":
        x, v, a, o = x * 0.35, v * 0.3, a * 0.12, o * 0.25
        live = one
    if task == "servo":
        m = (1.65 if shift else 1.1) * (1 + 0.2 * m)
        b = 0.42 + 0.08 * b
    rewards = []
    features = []
    eps = []
    for j in range(H):
        if task == "pendulum":
            c = x.cos()
            s = x.sin()
            q = v / 8
            obs = [one, c, s, q, c * q, s * q, s * c, q.abs() * q]
        elif task == "cart":
            p = x / 2.4
            q = v / 3
            s = a / 0.4
            k = o / 4
            obs = [one, p, q, s, k, p * s, s * k, s**2]
        else:
            q = v * 0.5
            obs = [
                one,
                x,
                q,
                x.abs() * x,
                q.abs() * q,
                x * q,
                (x - 0.42).relu(),
                (-x - 0.42).relu(),
            ]
        z = t.stack(obs, -1)
        e = expand(noise[j])
        mu = (z @ weight).squeeze(-1)
        u = (mu + SIG * e).tanh()
        if task == "pendulum":
            r = -(x.square() + 0.1 * v.square() + 0.004 * u.square()) / 10
            v = (v + 0.05 * ((19.5 if shift else 15) * s + 6 * u)).clamp(-8, 8)
            x = (x + 0.05 * v + t.pi) % (2 * t.pi) - t.pi
        elif task == "cart":
            c = a.cos()
            s = a.sin()
            h = 0.65 if shift else 0.5
            tmp = (10 * u + 0.1 * h * o.square() * s) / 1.1
            acc = (9.8 * s - c * tmp) / (h * (4 / 3 - 0.1 * c.square() / 1.1))
            xa = tmp - 0.1 * h * acc * c / 1.1
            r = live * (
                1 - 0.4 * (a / 0.4).square() - 0.3 * p.square() - 0.01 * u.square()
            )
            x, v, a, o = (
                x + 0.02 * v * live,
                v + 0.02 * xa * live,
                a + 0.02 * o * live,
                o + 0.02 * acc * live,
            )
            live = live * ((a.abs() < 0.4) & (x.abs() < 2.4))
        else:
            wall = b * (0.7 if j >= 28 else 1)
            force = 40 * ((x - wall).relu() - 0.55 * (-wall - x).relu())
            m1 = m * (1.65 if j >= 28 else 1)
            v = (v + 0.08 * (3 * u - 0.4 * v - 0.7 * x - force) / m1).clamp(-4, 4)
            x = (x + 0.08 * v).clamp(-3, 3)
            r = -x.square() - 0.12 * v.square() - 0.015 * u.square()
        rewards.append(r)
        if record:
            features.append(z)
            eps.append(e)
    reward = t.stack(rewards, -1)
    if not record:
        return reward.mean(-1).view(*w.shape[:-1], -1)
    return t.stack(features, 2), t.stack(eps, 2), reward


def solve(a, b, reg):
    chol, info = t.linalg.cholesky_ex(a + reg * t.eye(a.size(-1), device=a.device))
    return (
        t.cholesky_solve(b[..., None], chol)
        .squeeze(-1)
        .masked_fill((info != 0)[..., None], float("nan"))
    )


def pairfit(x, y):
    return x.mT @ x, (x.mT @ y[..., None]).squeeze(-1)


def choose(g, d):
    # validation trajectory vectors g for score, g-d for trajectory
    center = lambda a: a - a.mean(-2, keepdim=True)
    p = dot(center(g), center(d))
    q = center(d).square().sum(-1)
    den = q.mean(-1).clamp_min(1e-9)
    u = (p.mean(-1) / den).clamp(0, 1)
    se = (p - q * u[..., None]).std(-1) / (p.size(-1) ** 0.5 * den)
    # bidirectional agreement: separate evaluation gradients for each half
    left, right = g.chunk(2, -2)
    a, c = d.chunk(2, -2)

    def utility(y, z, target):
        h = y.mean(-2) - z.mean(-2)
        norm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        norm0 = y.mean(-2).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return dot(target, (h / norm - y.mean(-2) / norm0).unsqueeze(-2))

    vote = t.cat([utility(left, a, right), utility(right, c, left)], -1)
    margin = vote.mean(-1)
    penalty = vote.std(-1) / vote.size(-1) ** 0.5
    return t.stack(
        [u, (u - se).clamp_min(0), (margin > 0).float(), (margin > penalty).float()], -1
    )


def critic(z, e, r, arm):
    n = z.size(0)
    y = r.flip(-1).cumsum(-1).flip(-1)
    clock = t.linspace(1, 1 / H, H, device=z.device).expand_as(y)
    f = t.cat(
        [
            z,
            z[..., 1:5].square(),
            clock[..., None],
            clock.square()[..., None],
            z[..., 1:5] * clock[..., None],
        ],
        -1,
    )
    k = f.size(-1)
    s = z * (e / SIG)[..., None]
    wt = s.square().sum(-1)

    def folds(x):
        return x.reshape(n, 4, B // 4, *x.shape[2:])

    def training(x):
        return x.roll(1, 1) + x.roll(2, 1)

    def ridge(weight):
        root = weight.sqrt()
        mat, vec = pairfit(
            folds(f * root[..., None]).flatten(2, 3), folds(y * root).flatten(2, 3)
        )
        return solve(training(mat), training(vec), 0.35)

    plain = ridge(t.ones_like(y))
    # normalize weights on fit folds alone, via equivalent ridge multiplier
    root = wt.sqrt()
    mat, vec = pairfit(
        folds(f * root[..., None]).flatten(2, 3), folds(y * root).flatten(2, 3)
    )
    scale = training(folds(wt).mean((2, 3))) / 2
    score = solve(training(mat), training(vec), 0.35 * scale[..., None, None])
    U = s.mT @ f
    G = dot(s.mT, y.unsqueeze(-2))

    def fitpair(x):
        x = folds(x)
        return t.cat([x.roll(1, 1), x.roll(2, 1)], 2)

    def demean(x):
        return (x - x.mean(2, keepdim=True)).flatten(2, 3)

    A, C = demean(fitpair(U)), demean(fitpair(G))
    mat, vec = pairfit(A, C - (A @ score.unsqueeze(-1)).squeeze(-1))
    scale = mat.diagonal(dim1=-1, dim2=-2).mean(-1)
    change = solve(mat, vec, 0.08 * scale[..., None, None] + 1e-4)
    val = lambda x: folds(x).roll(-1, 1)
    gs = val(G) - (val(U) @ score[:, :, None, :, None]).squeeze(-1)
    delta = (val(U) @ change[:, :, None, :, None]).squeeze(-1)
    gate = choose(gs, delta)
    allg = t.cat(
        [
            t.zeros_like(gate[..., :2]),
            t.ones_like(gate[..., :1]),
            0.5 * t.ones_like(gate[..., :1]),
            gate,
        ],
        -1,
    )
    size = allg.size(0)
    coeff = allg.gather(2, arm.reshape(size, 1, 1).expand(size, 4, 1)).squeeze(-1)
    beta = t.where(
        (arm == 0).view(size, 1, 1), plain, score + coeff[..., None] * change
    )
    pred = (folds(f).flatten(2, 3) @ beta[..., None]).view_as(y)
    adv = y - pred
    grad = (s * adv[..., None]).sum(2)
    var = folds(grad).var(2).sum(-1).mean(1)
    return adv, [adv.square().mean((1, 2)), var, coeff.mean(1)]


def update(state, z, e, adv, it):
    w, m, v = state
    n = w.size(1) * w.size(2)
    old = w.view(3 * n, D)
    x = z.flatten(1, 2)
    e = e.flatten(1, 2)
    # no batch centering, no sample-dependent scaling
    a = adv.flatten(1, 2)

    def step(x, w):
        return (x @ w.unsqueeze(-1)).squeeze(-1) / SIG

    def grad(x, y):
        return (x.mT @ y.unsqueeze(-1)).squeeze(-1) / (SIG * x.size(1))

    g = grad(x, e * a)
    lr = t.tensor([0.014, 0.04], device=w.device)[:, None, None]

    def adam(g, m, v, k, rate):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g.square()
        dw = rate * (m / (1 - 0.9**k)) / ((v / (1 - 0.999**k)).sqrt() + 1e-6)
        return dw, m, v

    delta = []
    mm = []
    vv = []
    for j, count in enumerate([4, 1]):
        sl = slice(j * n, (j + 1) * n)
        mj = m[j].view(n, D)
        vj = v[j].view(n, D)
        h = g[sl]
        d = 0
        for i in range(count):
            if i > 0:
                shift = step(x[sl], d)
                ratio = (shift * (e[sl] - 0.5 * shift)).clamp(-20, 20).exp()
                active = t.where(a[sl] > 0, ratio < 1.2, ratio > 0.8)
                h = grad(x[sl], (e[sl] - shift) * ratio * a[sl] * active)
            dd, mj, vj = adam(h, mj, vj, it * count + i + 1, lr[j])
            d = d + dd
        delta.append(d)
        mm.append(mj)
        vv.append(vj)
    # analytical empirical Fisher and backtracking for the fixed-variance Gaussian
    xt = x[2 * n :]
    gt = g[2 * n :]
    fisher = (xt.mT @ xt) / (SIG**2 * xt.size(1))
    d = solve(fisher, gt, 0.02)
    d = d * (0.02 / dot(d, gt).clamp_min(1e-10)).sqrt()[:, None]
    st = step(xt, d)
    picked = t.zeros_like(d)
    for j in reversed(range(7)):
        h = st * (0.5**j)
        r = (h * (e[2 * n :] - 0.5 * h)).clamp(-20, 20).exp()
        accept = (h.square().mean(1) <= 0.02) & (((r - 1) * a[2 * n :]).mean(1) > 0)
        picked = t.where(accept[:, None], d * (0.5**j), picked)
    delta.append(picked)
    dw = t.cat(delta)
    return (
        (old + dw).view_as(w),
        t.stack(mm).view_as(m),
        t.stack(vv).view_as(v),
    ), 0.5 * step(x, dw).square().mean(1)


def stats(x):
    return x.mean(-1), x.sort(-1).values[..., : x.size(-1) // 10].mean(-1)


def write(file, data):
    with file.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(data)


def init(ids):
    w = t.zeros((3, len(ids), 8, D), device=device)
    return w, t.zeros_like(w[:2]), t.zeros_like(w[:2])


class GraphRollout:
    """Capture only the deterministic environment. Fresh draws stay outside."""

    def __init__(self, task, w, panel, shift):
        self.w = w.clone()
        self.panel = tuple(x.clone() for x in panel)

        def run():
            return rollout(task, self.w, self.panel, shift)

        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            reference = run()
        t.cuda.current_stream().wait_stream(stream)
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph):
            self.result = run()
        self.graph.replay()
        for a, b in zip(reference, self.result):
            t.testing.assert_close(a, b, rtol=0, atol=0)

    def __call__(self, w, panel):
        self.w.copy_(w)
        for dst, src in zip(self.panel, panel):
            dst.copy_(src)
        self.graph.replay()
        return self.result


def batch(task, ids, shift):
    state = init(ids)
    arm = t.arange(8, device=device).repeat(3 * len(ids))
    log = []
    for it in range(128):
        panel = random_panel(task, ids, it, B, 0)
        if it == 0:
            sim = GraphRollout(task, state[0], panel, shift)
        z, e, r = sim(state[0], panel)
        adv, diag = critic(z, e, r, arm)
        state, kl = update(state, z, e, adv, it)
        log.append(
            t.stack([r.mean((1, 2)), *diag, kl], -1).view(*state[0].shape[:3], 5)
        )
    val = rollout(task, state[0], random_panel(task, ids, 128, 512, 1), shift, False)
    curve = t.stack(log).view(8, 16, *log[0].shape).mean(1).cpu().numpy()
    out = t.stack(stats(val), -1).cpu().numpy()
    assert np.isfinite(curve).all() and np.isfinite(out).all()
    data = []
    trends = []
    for i, j, k in np.ndindex(*out.shape[:3]):
        key = dict(task=task, algo=ALG[i], seed=ids[j], arm=ARMS[k])
        data.append(dict(**key, final=out[i, j, k, 0], tail=out[i, j, k, 1]))
        for u, row in enumerate(curve[:, i, j, k]):
            trends.append(
                dict(
                    **key,
                    updates=16 * (u + 1),
                    **dict(zip(["train", "mse", "variance", "gate", "kl"], row)),
                )
            )
    return data, trends, state[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--chunk", type=int, default=6)
    args = ap.parse_args()
    start, num = STAGES[args.stage]
    root = Path(args.stage)
    root.mkdir(exist_ok=True)
    print(t.__version__, t.cuda.get_device_name(), flush=True)
    meta = []
    for task in TASKS:
        data = []
        trends = []
        weights = []
        for i in range(0, num, args.chunk):
            ids = list(range(start + i, start + min(num, i + args.chunk)))
            t.cuda.reset_peak_memory_stats()
            tic = time.perf_counter()
            d, h, w = batch(task, ids, args.stage == "shift")
            data.extend(d)
            trends.extend(h)
            weights.append(w)
            meta.append(
                dict(
                    task=task,
                    start=ids[0],
                    count=len(ids),
                    seconds=round(time.perf_counter() - tic, 3),
                    gpu_MB=int(t.cuda.max_memory_allocated() / 1e6),
                )
            )
            print(meta[-1], flush=True)
        write(root / (task + ".csv"), data)
        write(root / (task + "_curve.csv"), trends)
        np.save(root / (task + ".npy"), np.concatenate(weights, axis=1))
        (root / "timing.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
