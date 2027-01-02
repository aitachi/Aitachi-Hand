"""B13–15. Neural policy and twin cross-fitted neural baselines on a CUDA device."""

from pathlib import Path
import argparse, json, time
import torch as t
import numpy as np
import pandas as pd
from train import H, B, SIG
from analyze import inference

ARMS = ["mse", "score", "adam", "shrink", "permuted"]
ALG = ["ppo", "a2c"]
TASKS = ["pendulum", "servo", "wheel"]
STAGES = {
    "dev": (9100, 2),
    "tune": (9200, 6),
    "confirm": (9300, 24),
    "transfer": (9400, 24),
    "repeat": (9600, 72),
}
WIDTH = 32
ITER = 128
DEVICE = "cuda"
ROOT = Path("neural")


def weights(w):
    return w[:, :-WIDTH].view(len(w), -1, WIDTH), w[:, -WIDTH:]


def forward(w, x):
    u, v = weights(w)
    h = (x @ u).tanh()
    return h, (h @ v.unsqueeze(-1)).squeeze(-1)


def backward(w, x, h, d):
    _, v = weights(w)
    dh = (1 - h.square()) * v[:, None, :] * d.unsqueeze(-1)
    g1 = x.mT @ dh
    g2 = h.mT @ d.unsqueeze(-1)
    return t.cat([g1.flatten(1), g2.squeeze(-1)], 1) / x.size(1)


def adam(w, m, v, g, n, rate):
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g.square()
    w = w + rate * (m / (1 - 0.9**n)) / ((v / (1 - 0.999**n)).sqrt() + 1e-6)
    return w, m, v


def forecast(m, v, n):
    # Scalar factors shared by all coordinates disappear under mean normalization.
    if not n:
        return t.ones_like(m)
    g = m / (1 - 0.9**n)
    a = 0.9 * m + 0.1 * g
    b = (0.999 * v + 0.001 * g.square()).sqrt().clamp_min(1e-20)
    c = b + 1e-6 * (1 - 0.999 ** (n + 1)) ** 0.5
    return 0.1 / c - 0.001 * g * a / (b * c.square())


def scores(w, x, h, e, metric):
    # Exact diagonal push-forward without materializing the per-sample gradients
    _, v = weights(w)
    a, b = weights(metric)
    dh2 = ((1 - h.square()) * v[:, None, :]).square()
    return (((x.square() @ a) * dh2).sum(-1) + (h.square() * b[:, None, :]).sum(-1)) * (
        e / SIG
    ).square()


def weighted(w, m, v, x, e, h, arm, it, radius=0.015):
    n = len(w) // 2
    q = t.cat([forecast(m[:n], v[:n], 4 * it), forecast(m[n:], v[n:], it)]).square()
    q = (q / q.mean(-1, keepdim=True).clamp_min(1e-15)).clamp(0.05, 20)
    # Fixed cyclic permutation on coordinates, preserving the spectrum, scrambling alignment
    q = t.where((arm == 4)[:, None], q.roll(q.size(1) // 2, 1), q)
    projected = scores(w, x, h, e, q)
    raw = scores(w, x, h, e, t.ones_like(q))

    def normalize(g):
        g = g.view(len(w), 2, -1)
        return g / g.mean(-1, keepdim=True).clamp_min(1e-15)

    r = normalize(raw)
    p = normalize(projected)
    # limit the RMS weight perturbation relative to the score weights
    dist = (p - r).square().mean(-1, keepdim=True).sqrt()
    alpha = (radius / dist.clamp_min(1e-9)).clamp(max=1)
    ww = t.where((arm == 3)[:, None, None], r + alpha * (p - r), p)
    ww = t.where((arm == 1)[:, None, None], r, ww)
    ww = t.where((arm == 0)[:, None, None], 1.0, ww)
    return ww.flatten(0, 1), alpha.mean((1, 2)), dist.mean((1, 2))


def panel(task, ids, it, width):
    def draw(seed):
        g = t.Generator(device=DEVICE).manual_seed(
            seed * 100000 + TASKS.index(task) * 10000 + it
        )
        return 2 * t.rand(5, width, generator=g, device=DEVICE) - 1, t.randn(
            H, width, generator=g, device=DEVICE
        )

    u, e = zip(*(draw(i) for i in ids))
    return t.stack(u, 1), t.stack(e, 1)


def simulate(task, w, p, record=True):
    init, eps = p

    def expand(s):
        return s[None, :, None, :].expand(2, -1, len(ARMS), -1).flatten(0, 2)

    x, v, m, b, o = map(expand, init)
    one = t.ones_like(x)
    if task == "pendulum":
        x = x * t.pi
    elif task == "servo":
        m = 1.1 * (1 + 0.2 * m)
        b = 0.42 + 0.08 * b
    else:
        x = 1.25 * x
        o = 2 * o
    rewards = []
    features = []
    noise = []
    for j in range(H):
        if task == "servo":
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
        else:
            c, s = x.cos(), x.sin()
            q = v / 8
            obs = (
                [one, c, s, q, c * q, s * q, s * c, q.abs() * q]
                if task == "pendulum"
                else [one, c, s, q, o / 25, c * q, s * q, q * o / 25]
            )
        z = t.stack(obs, -1)
        e = expand(eps[j])
        mu = forward(w, z)[1]
        u = (mu + SIG * e).tanh()
        if task == "pendulum":
            r = -(x.square() + 0.1 * v.square() + 0.004 * u.square()) / 10
            v = (v + 0.05 * (15 * s + 6 * u)).clamp(-8, 8)
            x = (x + 0.05 * v + t.pi) % (2 * t.pi) - t.pi
        elif task == "servo":
            wall = b * (0.7 if j >= 28 else 1)
            force = 40 * ((x - wall).relu() - 0.55 * (-wall - x).relu())
            v = (
                v
                + 0.08
                * (3 * u - 0.4 * v - 0.7 * x - force)
                / (m * (1.65 if j >= 28 else 1))
            ).clamp(-4, 4)
            x = (x + 0.08 * v).clamp(-3, 3)
            r = -x.square() - 0.12 * v.square() - 0.015 * u.square()
        else:
            # Absolute wheel rate o; equal and opposite internal torque.
            tau = 5 * u - 0.06 * (o - v)
            r = (
                -(
                    x.square()
                    + 0.12 * v.square()
                    + 0.002 * o.square()
                    + 0.02 * u.square()
                )
                / 10
            )
            v = v + 0.05 * (5 * s - 0.08 * v - tau)
            o = o + 0.05 * tau / 0.18
            x = (x + 0.05 * v + t.pi) % (2 * t.pi) - t.pi
        rewards.append(r)
        if record:
            features.append(z)
            noise.append(e)
    rewards = t.stack(rewards, 2)
    if not record:
        return rewards.mean(2)
    return t.stack(features, 2).flatten(1, 2), t.stack(noise, 2).flatten(1, 2), rewards


class Graph:
    def __init__(self, task, w, p):
        self.w = w.clone()
        self.p = [x.clone() for x in p]
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            ref = simulate(task, w, p)
        t.cuda.current_stream().wait_stream(stream)
        self.g = t.cuda.CUDAGraph()
        with t.cuda.graph(self.g):
            self.result = simulate(task, self.w, self.p)
        self.g.replay()
        for a, b in zip(ref, self.result):
            t.testing.assert_close(a, b, rtol=0, atol=0)

    def __call__(self, w, p):
        self.w.copy_(w)
        for x, y in zip(self.p, p):
            x.copy_(y)
        self.g.replay()
        return self.result


def initialize(ids):
    def init(seed, d, scale):
        g = t.Generator(device=DEVICE).manual_seed(seed * 1000 + d)
        u = t.randn(d, WIDTH, device=DEVICE, generator=g) * 0.5
        v = t.randn(WIDTH, device=DEVICE, generator=g) * scale
        return t.cat((u.flatten(), v))

    def make(d, s):
        a = t.stack([init(seed, d, s) for seed in ids])
        a = a.repeat(2, 1).repeat_interleave(len(ARMS), 0)
        if d == 9:
            a = a.repeat_interleave(2, 0)
        return a, t.zeros_like(a), t.zeros_like(a)

    return make(8, 0.015), make(9, 0.02)


def critic(state, x, r, wt, it):
    y = r.flip(-1).cumsum(-1).flip(-1).view(2 * len(x), -1) / H
    clock = t.linspace(1, 1 / H, H, device=x.device).expand_as(r).reshape(len(y), -1, 1)
    f = t.cat([x.reshape(len(y), -1, 8), clock], -1)
    for j in range(4):
        w, m, v = state
        h, pred = forward(w, f)
        g = backward(w, f, h, (y - pred) * wt)
        state = adam(w, m, v, g, 4 * it + j + 1, 0.005)
    other = state[0].view(len(x), 2, -1).flip(1).flatten(0, 1)
    pred = forward(other, f)[1]
    adv = (y - pred).reshape(len(x), -1) * H
    return state, adv


def actor(state, x, e, h, a, it):
    w, m, v = state
    n = len(w) // 2
    g = backward(w, x, h, e * a / SIG)
    p = adam(w[:n], m[:n], v[:n], g[:n], 4 * it + 1, 0.002)
    ac = adam(w[n:], m[n:], v[n:], g[n:], it + 1, 0.006)
    base = (h @ w[:, -WIDTH:, None]).squeeze(-1)
    for j in range(1, 4):
        k, y = forward(p[0], x[:n])
        d = (y - base[:n]) / SIG
        ratio = (d * (e[:n] - 0.5 * d)).clamp(-20, 20).exp()
        clip = t.where(a[:n] > 0, ratio < 1.2, ratio > 0.8)
        grad = backward(p[0], x[:n], k, ratio * clip * a[:n] * (e[:n] - d) / SIG)
        p = adam(*p, grad, 4 * it + j + 1, 0.002)
    out = tuple(t.cat([u, v]) for u, v in zip(p, ac))
    kl = 0.5 * ((forward(out[0], x)[1] - base) / SIG).square().mean(1)
    return out, kl


def fit(task, ids):
    a, c = initialize(ids)
    arm = t.arange(len(ARMS), device=DEVICE).repeat(2 * len(ids))
    log = []
    for it in range(ITER):
        p = panel(task, ids, it, B)
        if not it:
            sim = Graph(task, a[0], p)
        x, e, r = sim(a[0], p)
        h, _ = forward(a[0], x)
        wt, alpha, dist = weighted(
            *a, x, e, h, arm, it, 0.35 if ids[0] < 9200 else 0.015
        )
        c, adv = critic(c, x, r, wt, it)
        a, kl = actor(a, x, e, h, adv, it)
        log.append(
            t.stack(
                [
                    r.mean((1, 2)),
                    adv.square().mean(-1),
                    kl,
                    alpha,
                    dist,
                    1 / wt.square().mean(1).view(-1, 2).mean(1),
                ],
                -1,
            )
        )
    return a[0], t.stack(log).view(ITER, 2, len(ids), len(ARMS), -1)


def evaluate(task, w, ids):
    episodes = simulate(task, w, panel(task, ids, ITER, 512), False).view(
        2, len(ids), len(ARMS), 512
    )
    return t.stack([episodes.mean(-1), episodes.sort(-1).values[..., :51].mean(-1)], -1)


def run(stage, chunk):
    path = ROOT / stage
    path.mkdir(exist_ok=True, parents=True)
    start, n = STAGES[stage]
    tasks = TASKS[:2] if stage != "transfer" else TASKS[2:]
    rows = []
    timing = []
    for task in tasks:
        logs = []
        weights = []
        for i in range(0, n, chunk):
            ids = list(range(start + i, start + min(i + chunk, n)))
            tic = time.perf_counter()
            t.cuda.reset_peak_memory_stats()
            w, log = fit(task, ids)
            res = evaluate(task, w, ids).cpu().numpy()
            trace = log.cpu().numpy()
            assert np.isfinite(res).all() and np.isfinite(trace).all()
            logs.append(trace)
            weights.append(w.view(2, len(ids), len(ARMS), -1).cpu().numpy())
            for a, b, k in np.ndindex(*res.shape[:3]):
                rows.append(
                    dict(
                        task=task,
                        algo=ALG[a],
                        seed=ids[b],
                        arm=ARMS[k],
                        final=res[a, b, k, 0],
                        tail=res[a, b, k, 1],
                        **dict(
                            zip(
                                [
                                    "train",
                                    "mse",
                                    "kl",
                                    "shrink_factor",
                                    "distance",
                                    "ess_ratio",
                                ],
                                trace[:, a, b, k].mean(0),
                            )
                        ),
                    )
                )
            timing.append(
                dict(
                    task=task,
                    start=ids[0],
                    n=len(ids),
                    seconds=round(time.perf_counter() - tic, 3),
                    gpu_mb=int(t.cuda.max_memory_allocated() / 1e6),
                )
            )
            print(timing[-1], flush=True)
        np.save(path / (task + "_trace.npy"), np.concatenate(logs, axis=2))
        np.save(path / (task + "_actor.npy"), np.concatenate(weights, axis=1))
    df = pd.DataFrame(rows)
    df.to_csv(path / "results.csv", index=False)
    (path / "timing.json").write_text(json.dumps(timing, indent=2))
    print(
        df.groupby(["task", "algo", "arm"]).final.mean().unstack().round(6).to_string()
    )


def lock():
    tab = pd.read_csv(ROOT / "tune/results.csv")
    assert len(tab) == 120 and tab.seed.nunique() == 6
    out = []
    for task in TASKS:
        for a in ALG:
            sub = tab[tab.algo == a]
            if task != "wheel":
                sub = sub[sub.task == task]
            y = sub.groupby("arm").final.mean()
            f = y[ARMS[:2]].idxmax()
            o = y[ARMS[2:4]].idxmax()
            out.append(
                dict(task=task, algo=a, fixed=f, aware=o, tuning_delta=y[o] - y[f])
            )
    return pd.DataFrame(out)


def stats(stage):
    d = pd.read_csv(ROOT / stage / "results.csv")
    locked = pd.read_csv(ROOT / "locked.csv")
    pd.testing.assert_frame_equal(locked, lock())
    group = ["task", "algo", "seed"]
    tab = d.pivot(index=group, columns="arm", values="final")
    assert tab.shape == ((96 if stage == "confirm" else 48), 5)
    meta = d.merge(locked)
    for k in ["fixed", "aware"]:
        tab[k] = meta[meta.arm == meta[k]].set_index(group).final
    out = []
    for a, b in [
        ("aware", "fixed"),
        ("adam", "score"),
        ("shrink", "adam"),
        ("adam", "permuted"),
        ("score", "mse"),
    ]:
        diff = tab[a] - tab[b]
        for (task, algo), x in list(diff.groupby(level=[0, 1])) + [
            (("all", "all"), diff.groupby("seed").mean())
        ]:
            out.append(dict(task=task, algo=algo, contrast=a + "-" + b, **inference(x)))
    res = pd.DataFrame(out)
    res.to_csv(ROOT / stage / "summary.csv", index=False)
    print(
        res.loc[
            (res.task == "all") | (res.contrast == "aware-fixed"),
            ["task", "algo", "contrast", "delta", "lo", "hi", "p", "wins"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES) + ["lock"])
    ap.add_argument("--chunk", type=int, default=6)
    arg = ap.parse_args()
    if arg.stage == "lock":
        choices = lock()
        choices.to_csv(ROOT / "locked.csv", index=False)
        print(choices)
    else:
        run(arg.stage, arg.chunk)
        if arg.stage in ["confirm", "transfer"]:
            stats(arg.stage)
