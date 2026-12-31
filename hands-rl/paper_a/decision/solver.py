"""One invocation fits one review round. No chaining or scheduler."""

from pathlib import Path
import torch as t
import csv, sys, json, time
from world import transition, features, TASKS

t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32 = False
arms = [
    "full",
    "small",
    "medium",
    "rich",
    "mse",
    "gap",
    "sign",
    "blend",
    "guard",
    "soft",
    "line",
    "adaptive",
    "switch",
    "path",
    "anchor",
    "paired",
    "fixedmix",
    "veto",
    "bound",
]


def solve(X, y, reg):
    xt = X.transpose(-1, -2)
    eye = t.eye(X.size(-1), device=X.device)
    return t.linalg.solve(xt @ X + eye * X.size(-2) * reg, xt @ y)


def choose(x, a, y, cfg):
    S, N, D = x.shape
    m = int(N * cfg.get("frac", 0.75))
    reg = cfg.get("reg", 0.002)
    X = t.cat([x, x * a], 2)
    full = solve(X, y, reg)
    # All candidates share rich state features. Vary contrast capacity only.
    fits = []
    for k, ridge in zip(cfg.get("width", [3, 6, 16]), cfg.get("ridges", [reg] * 3)):
        w = solve(X[:, :m, : D + k], y[:, :m], ridge)
        fits.append(t.nn.functional.pad(w, (0, 0, 0, D - k)))
    w = t.cat(fits, 2)
    h = x[:, m:] @ w[:, D:]
    pred = X[:, m:] @ w
    b = x[:, m:] @ w[:, :D, -1:]
    z = a[:, m:] * (y[:, m:] - b)
    scale = (
        (x[:, :m] @ w[:, D:, -1:]).square().mean(1, keepdim=True).sqrt().clamp_min(1e-5)
    )
    losses = [
        (pred - y[:, m:]).square(),
        h.square() - 2 * h * z,
        -scale * t.where(h > 0, 1.0, -1.0) * z,
    ]
    lam = cfg.get("lam", 0.5)
    loss = (1 - lam) * losses[1] + lam * losses[2]

    def pick(scores):
        return t.nn.functional.one_hot(scores.argmin(1), 3).float()

    delta = loss - loss[:, :, -1:]
    penalty = cfg.get("penalty", 1.0) * delta.std(1) / (N - m) ** 0.5
    weights = [pick(L.mean(1)) for L in losses + [loss]]
    weights.append(pick(delta.mean(1) + penalty))
    temp = cfg.get("temp", 0.5)
    weights.append(t.softmax(-delta.mean(1) / (temp * scale[:, 0].square()), 1))
    weights = t.stack(weights, 2)
    # Validation improvement = 2 alpha E[q] - alpha^2 E[d^2]
    d = h[:, :, 1] - h[:, :, 2]
    q = (z[:, :, 0] - h[:, :, 2]) * d
    denom = d.square().mean(1).clamp_min(1e-12)
    se = q.std(1) / (N - m) ** 0.5
    alpha = (
        t.stack([q.mean(1), q.mean(1) - cfg.get("kappa", 0.5) * se], 1) / denom[:, None]
    )
    alpha = alpha.clamp(0, 1)
    extra = t.stack([t.zeros_like(alpha), alpha, 1 - alpha], 1)
    weights = t.cat([weights, extra], 2)
    # Differences vanish exactly where the candidate keeps the reference action.
    grid = t.linspace(0, 1, 9, device=x.device)
    scores = h[:, :, 2:] + d[:, :, None] * grid
    actions = t.where(scores > 0, 1.0, -1.0)
    change = (actions - actions[:, :, :1]) * z
    gain = change.mean(1)
    spread = change.std(1) / (N - m) ** 0.5
    # A path-dependent cost penalizes large movement with no observable flips.
    move = (scores - h[:, :, 2:]).square().mean(1) / scale[:, 0]
    risk = gain - cfg.get("eta", 1.0) * spread - cfg.get("cost", 0.05) * move
    step = t.stack([grid[gain.argmax(1)], grid[risk.argmax(1)]], 1)
    weights = t.cat([weights, t.stack([t.zeros_like(step), step, 1 - step], 1)], 2)
    # Center matched changes at the validation MSE winner. Paired losses cancel shared noise.
    ref = weights[:, :, :1]

    def centered(L):
        return L - (L * ref.transpose(1, 2)).sum(2, keepdim=True)

    dg = centered(losses[1])
    ds = centered(losses[2])
    # Estimate a stabilized directional utility along *each* challenger, in gap units squared.
    dl = lam * ds + (1 - lam) * dg
    risk = dl.mean(1) + cfg.get("rho", 0.5) * dl.std(1) / (N - m) ** 0.5
    use = pick(risk)
    # Keep the anchor on a tie
    use = t.where((risk.amin(1) < -1e-10)[:, None], use, ref[:, :, 0])
    # shrink the selected challenger to the anchor using the excess-risk margin
    advantage = (-risk.amin(1)).clamp_min(0)
    gap_move = (h * (use - ref[:, :, 0])[:, None, :]).sum(2).square().mean(1)
    beta = advantage / (advantage + cfg.get("shrink", 0.1) * gap_move + 1e-10)
    combo = ref[:, :, 0] + beta[:, None] * (use - ref[:, :, 0])
    fixed = 0.5 * ref[:, :, 0] + 0.5 * weights[:, :, 3]
    weights = t.cat([weights, t.stack([use, combo, fixed], 2)], 2)
    # Refuse the proposed update if its supporting model loses too much
    # prediction accuracy against the anchor. Threshold is heuristic, not a CI.
    diff = (centered(losses[0]) * use[:, None, :]).sum(2)
    eligible = diff.mean(1) <= cfg.get("tol", 1.0) * diff.std(1) / (N - m) ** 0.5
    veto = t.where(eligible[:, None], combo, ref[:, :, 0])
    hard = t.where(eligible[:, None], use, ref[:, :, 0])
    weights = t.cat([weights, t.stack([veto, hard], 2)], 2)
    if cfg.get("refit", False):
        fitted = []
        for k, ridge in zip(cfg.get("width", [3, 6, 16]), cfg.get("ridges", [reg] * 3)):
            u = solve(X[:, :, : D + k], y, ridge)
            fitted.append(t.nn.functional.pad(u, (0, 0, 0, D - k)))
        w = t.cat(fitted, 2)
    chosen = w[:, D:] @ weights
    return full, t.cat([full[:, D:], w[:, D:], chosen], 2), weights


def draw(seeds, n, H, device):
    return t.stack(
        [
            t.randn(
                (H, n, 5),
                generator=t.Generator(device=device).manual_seed(j),
                device=device,
            )
            for j in seeds
        ]
    )


def query(task, s, cfg):
    x, v, a, z1, z2 = s.unbind(-1)
    x = x.erf()
    v = v.erf()
    a = t.where(a > 0, 1.0, -1.0)
    noise = s[..., 3:] if task == "sense" else z1
    u, w, r = transition(
        task, x, v, a, noise, cfg.get("train_shift", 0), cfg.get("fee", 0.04)
    )
    return features(x, v), a[..., None], r[..., None], features(u, w)


def run(task, seeds, cfg, device):
    H = 12
    D = 16
    n = cfg.get("n", 2048)
    m = cfg.get("eval", 512)
    gamma = 0.97
    data = draw(seeds, n, H, device)
    policies = []
    choices = []
    W = None
    for j in reversed(range(H)):
        X, a, y, Xp = query(task, data[:, j], cfg)
        if W is not None:
            y = y + gamma * (Xp @ W[:, :D] + (Xp @ W[:, D:]).abs())
        W, p, c = choose(X, a, y, cfg)
        choices.append(c)
        policies.append(p)
    del data
    # All evaluation starts, noise and shocks are separate from fitting.
    e = draw([i + 100000000 for i in seeds], m, H, device)
    x = e[:, 0, :, 0:1].erf()
    v = e[:, 0, :, 1:2].erf()
    score = 0
    reads = 0
    for j, p in enumerate(reversed(policies)):
        f = features(x, v)
        g = (f * p[:, None].transpose(-1, -2)).sum(-1)
        a = t.where(g > 0, 1.0, -1.0)
        noise = e[:, j, :, None, 3:] if task == "sense" else e[:, j, :, 3:4]
        x, v, r = transition(
            task, x, v, a, noise, cfg.get("shift", 0), cfg.get("fee", 0.04)
        )
        score = score + (gamma**j) * r
        reads = reads + (a > 0).float()
    assert t.isfinite(score).all()
    values = score.mean(1).cpu().numpy()
    tail = score.topk((m + 9) // 10, dim=1, largest=False).values.mean(1).cpu().numpy()
    cost = reads.mean(1).cpu().numpy()
    return (
        values,
        tail,
        cost,
        t.stack(policies).cpu().numpy(),
        t.stack(choices).cpu().numpy(),
    )


if __name__ == "__main__":
    import numpy as np

    path = Path(sys.argv[1])
    cfg = json.loads(path.read_text(encoding="utf8"))
    nr = cfg["round"]
    assert path.stem == f"r{nr:02}"
    start = time.time()
    rows = []
    weights = {}
    for task in cfg["tasks"]:
        seeds = [
            63000000 + 100000 * nr + 1000 * TASKS.index(task) + i
            for i in range(cfg.get("seeds", 16))
        ]
        V, T, C, W, G = run(task, seeds, cfg, "cuda")
        weights[task] = W
        weights[task + "_choices"] = G
        for i, seed in enumerate(seeds):
            for j, arm in enumerate(arms):
                rows.append([task, seed, arm, V[i, j], T[i, j], C[i, j]])
        print(task, "finished", flush=True)
    with path.with_suffix(".csv").open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["task", "seed", "arm", "return", "lower_tail", "positive_actions"])
        w.writerows(rows)
    np.savez_compressed(path.with_suffix(".npz"), **weights)
    print(t.cuda.get_device_name(), round(time.time() - start, 2), "seconds")
