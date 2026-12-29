"""Two-stage sensing policy. Exact expectation over all four simulated continuations."""

import json
import subprocess
import sys
import time

import numpy as np
import torch as t

from world import BASE, NAMES, R, library, simulate


def init(c):
    width = c.get("width", 32)
    return [
        t.nn.Sequential(t.nn.Linear(n, width), t.nn.SiLU(), t.nn.Linear(width, 5))
        for n in (11, 22)
    ]


def logits(models, d, c):
    ix = d["method"][:, None]
    x = d["f0"]
    u = d["f1"]
    if c.get("blind"):
        u = u.clone()
        u[:, :, [11, 12, 13, 16, 17, 20, 21]] = 0
    if c.get("partial"):
        u = u.clone()
        u[:, :, [13, 20]] = 0
    if c.get("primary"):
        u = u.clone()
        u[1, :, 19] = -1
    a = models[0](x).gather(1, ix).flatten()
    b = models[1](u).gather(2, ix.expand(2, -1, -1)).squeeze(-1)
    return a, b


def act(models, d, c):
    a, b = logits(models, d, c)
    one = a > c.get("cut0", 0)
    two = t.where(one, b[1], b[0]) > c.get("cut1", 0)
    return one.long() * 2 + two.long()


def values(d):
    price = t.tensor([0.0, 0.01, 0.01, 0.02])
    net = d["y"] - price
    return net - net[:, 2:3], d["ok"] - d["ok"][:, 2:3]


def learn(d, c):
    models = init(c)
    opt = t.optim.Adam(
        [p for model in models for p in model.parameters()], lr=c.get("lr", 0.012)
    )
    diff, delta = values(d)
    tail = (d["y"][:, 2:3] - d["y"]).relu()
    eta = t.full((5,), 0.02)
    group = d["method"]
    dual = t.full((5,), float(c.get("success", 0)))
    risk = t.full((5,), float(c.get("risk", 0)))
    q = c.get("tail", 0.05)

    def avg(x):
        return x.reshape(5, -1).mean(1)

    records = []
    for epoch in range(c.get("epochs", 64)):
        a, b = logits(models, d, c)
        p, h = a.sigmoid(), b.sigmoid()
        probs = t.stack(
            [(1 - p) * (1 - h[0]), (1 - p) * h[0], p * (1 - h[1]), p * h[1]], 1
        )

        def expectation(x, probs=probs):
            return avg((probs * x).sum(1))

        utility = expectation(diff)
        benefit = expectation(delta)
        excess = tail - eta[group, None]
        cv = eta + expectation(excess.relu()) / q
        obj = utility + dual * benefit - risk * cv
        entropy = expectation(-probs.clamp_min(1e-8).log())
        loss = -(obj + c.get("entropy", 0.0002) * entropy).sum()
        opt.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(
            [p for model in models for p in model.parameters()], 1.0
        )
        opt.step()
        with t.no_grad():
            records.append(
                t.stack([utility, benefit, cv, dual.clone(), risk.clone(), eta.clone()])
            )
            eta = (eta + 0.003 * (expectation((excess > 0).float()) / q - 1)).clip(0, 1)
            dual = (dual - c.get("dual", 0) * benefit).clip(0, 5)
            risk = (risk + c.get("penalty", 0) * (cv - c.get("budget", 0.04))).clip(
                0, 0.5
            )
    return models, t.stack(records)


@t.no_grad()
def score(d, a, mask):
    net, succ = values(d)

    def chosen(x):
        return x.gather(1, a[:, None]).flatten()[mask]

    x = chosen(net)
    s = chosen(succ)
    counts = t.tensor([0.0, 1.0, 1.0, 2.0])[a][mask]
    loss = chosen((d["y"][:, 2:3] - d["y"]).relu())
    return [
        len(x),
        x.mean().item(),
        s.mean().item(),
        counts.mean().item(),
        (a[mask] == 3).float().mean().item(),
        (a[mask] == 1).float().mean().item(),
        int((s < 0).sum()),
        int((s > 0).sum()),
        loss.topk(int(np.ceil(0.05 * len(x)))).values.mean().item(),
    ]


FIELDS = ["n", "net", "succ", "reads", "both", "defer", "harm", "rescue", "tail"]


def summarize(d, a):
    return {
        name: dict(zip(FIELDS, score(d, a, mask), strict=True))
        for name, mask in [
            ("all", d["method"] >= 0),
            *[(m, d["method"] == i) for i, m in enumerate(NAMES)],
            ("contact", d["hit"]),
            ("late", d["event"] == 18),
        ]
    }


def save(i, models, curve, rows, c, meta):
    arrays = {
        f"p{k}": p.detach().cpu().numpy()
        for k, p in enumerate(p for m in models for p in m.parameters())
    }
    np.savez(R / f"actor{i}.npz", **arrays, curve=curve.cpu().numpy())
    (R / f"fit{i}.json").write_text(
        json.dumps({"config": c, "rows": rows, "meta": meta}, indent=1)
    )


def load(i):
    c = json.loads((R / f"fit{i}.json").read_text())["config"]
    models = init(c)
    with np.load(R / f"actor{i}.npz") as f, t.no_grad():
        for k, p in enumerate(p for m in models for p in m.parameters()):
            p.copy_(t.as_tensor(f[f"p{k}"]))
    return models, c


def run(i, c, dev):
    assert 1 <= i <= 20 and not (R / f"fit{i}.json").exists()
    if i > 1:
        assert (R / f"review{i - 1}.md").exists()
    path = R / f"gpu{i}.csv"
    with path.open("w") as f:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            stdout=f,
        )
        start = time.perf_counter()
        try:
            d = simulate(library(f"fit{i}"), c.get("n", 4096), 155000 + i)
            t.manual_seed(165000 + i)
            models, curve = learn(d, c)
            t.cuda.synchronize()
        finally:
            elapsed = time.perf_counter() - start
            proc.terminate()
            proc.wait()
    log = np.loadtxt(path, delimiter=",", ndmin=2)
    rows = summarize(dev, act(models, dev, c))
    save(
        i,
        models,
        curve,
        rows,
        c,
        {
            "seconds": elapsed,
            "gpu": t.cuda.get_device_name(),
            "avg": log[:, 0].mean(),
            "peak": log[:, 2].max(),
            "n": len(d["method"]),
        },
    )
    print(i, elapsed, rows["all"], flush=True)


def development():
    return simulate(library_dev(), 1024, 180001)


def library_dev():
    with np.load(BASE / "contact_value/runs/dev0.npz") as f:
        return tuple(t.as_tensor(f[k]) for k in ["task", "method", "w"])


if __name__ == "__main__":
    t.set_default_device("cuda")
    run(int(sys.argv[1]), json.loads(sys.argv[2]), development())
