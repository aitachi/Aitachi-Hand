"""One reviewed policy fit. All four continuations share a simulated prefix."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch as t

R = Path("runs")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "recheck"))
from agent import library_dev
from delay import simulate
from world import library


def data(lib, n, seed):
    chunks = []
    for lag in range(4):
        for law in range(2):
            d = simulate(lib, n, seed + lag * 2 + law, 0.14 * law, 4 * lag)
            if lag:
                assert t.equal(*d["f1"].unbind(0))
            if lag == 3:
                assert t.equal(d["y"][:, ::2], d["y"][:, 1::2])
            d["lag"] = t.full_like(d["method"], lag)
            d["law"] = t.full_like(d["method"], law)
            chunks.append(d)
    return {k: t.cat([z[k] for z in chunks], int(k == "f1")) for k in chunks[0]}


def network(c):
    w = c.get("width", 64)
    return t.nn.ModuleList(
        t.nn.Sequential(t.nn.Linear(j, w), t.nn.SiLU(), t.nn.Linear(w, 40))
        for j in (11, 23)
    )


def predict(net, d, c, single, ix=slice(None)):
    lag = d["lag"][ix]
    family = d["method"][ix]
    key = family if c.get("blind") else lag * 5 + family
    key = key + 20 * single
    u = d["f1"][:, ix]
    if c.get("no_error"):
        u = u.clone()
        u[:, :, [11, 12, 13, 16, 17, 20, 21]] = 0
    u = t.cat((u, t.arange(2, dtype=u.dtype)[:, None, None].expand(2, len(key), 1)), 2)
    a = net[0](d["f0"][ix]).gather(1, key[:, None])[:, 0]
    b = net[1](u).gather(2, key[None, :, None].expand(2, -1, -1))[:, :, 0]
    return a, b.masked_fill(lag[None, :] == 3, -80.0)


@t.no_grad()
def plans(net, d, c):
    def choose(a, b, cap, threshold):
        early = a > threshold
        late = t.where(early, b[1], b[0]) > c.get("late", 0)
        if cap:
            late = late & ~early
        return early.long() * 2 + late.long()

    a, b = predict(net, d, c, 0)
    x, y = predict(net, d, c, 1)
    free = choose(a, b, False, 0)
    return t.stack(
        [free, free.clamp_max(2), choose(x, y, True, 0), choose(x, y, True, 1)], 1
    )


def decide(net, d, c):
    paths = plans(net, d, c)
    return t.where(d["lag"] < 2, paths[:, 0], paths[:, 2])


def learn(d, c):
    net = network(c)
    opt = t.optim.Adam(net.parameters(), lr=c.get("lr", 0.014))
    gain = d["y"] - d["y"][:, 2:3]
    ok = d["ok"] - d["ok"][:, 2:3]
    loss = (-gain).relu()
    save = t.tensor([1.0, 0.0, 0.0, -1.0])
    group = d["lag"] * 5 + d["method"]
    penalty = t.full((40,), float(c.get("risk", 0.003)))
    trace = []
    for i in range(c["epochs"]):
        ix = t.randint(len(group), (c.get("batch", 32768),))
        single = t.randint(2, (len(ix),))
        g = group[ix] + 20 * single
        a, b = predict(net, d, c, single, ix)
        p = a.sigmoid()
        h0 = b[0].sigmoid()
        h1 = b[1].sigmoid() * (1 - single)
        prob = t.stack([(1 - p) * (1 - h0), (1 - p) * h0, p * (1 - h1), p * h1], 1)
        eta = c.get("eta", 0.05)
        excess = (loss[ix] - eta).relu() / 0.02
        harm = (-ok[ix]).relu()
        reward = (
            -c.get("harm", 0) * harm
            + gain[ix]
            + save * c.get("price", 0.01)
            + ok[ix] * c.get("success", 0.1)
            - penalty[g, None] * excess
        )
        entropy = -(prob * prob.clamp_min(1e-9).log()).sum(1)
        obj = (prob * reward).sum(1) + c.get("entropy", 0.0004) * entropy
        opt.zero_grad()
        (-obj.mean() * 100).backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with t.no_grad():
            cv = eta + t.zeros_like(penalty).scatter_add_(
                0, g, (prob * excess).sum(1)
            ) * 40 / len(g)
            trace.append(t.stack((cv, penalty.clone(), obj.mean().expand(40))))
            penalty = (penalty + c.get("dual", 0) * (cv - 0.15)).clip(0, 0.12)
    return net, t.stack(trace)


def fit(i, c):
    d = data(library(f"fit{i}"), c["n"], 1250000 + i * 20)
    t.manual_seed(1260000 + i)
    return learn(d, c)


def stats(d, a):
    k = t.arange(len(a))
    y = d["y"][k, a] - d["y"][:, 2]
    s = d["ok"][k, a] - d["ok"][:, 2]
    b = t.tensor([1.0, 0.0, 0.0, -1.0])[a]
    rows = []
    for j in range(4):
        m = d["lag"] == j
        rows.append(
            t.stack(
                [
                    (y[m] + 0.01 * b[m]).mean(),
                    s[m].mean(),
                    b[m].mean(),
                    (-y[m]).relu().topk(round(len(y[m]) * 0.02)).values.mean(),
                    (s[m] < 0).float().mean(),
                ]
            )
        )
    return (100 * t.stack(rows)).cpu().numpy()


def rank(z):
    u = np.array(z["rows"])
    return (
        int(((u[:, 1] >= 0) & (u[:, 2] > 0) & (u[:, 0] > 0)).sum()),
        u[:, 0].mean(),
        -z["i"],
    )


def run(i, c, dev):
    assert 1 <= i <= 20 and not (R / f"fit{i}.json").exists()
    if i > 1:
        assert (R / f"review{i - 1}.md").is_file()
    with open(R / f"gpu{i}.csv", "w") as f:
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
        try:
            start = time.perf_counter()
            net, curve = fit(i, c)
            t.cuda.synchronize()
            seconds = time.perf_counter() - start
        finally:
            proc.terminate()
            proc.wait()
    vals = stats(dev, decide(net, dev, c))
    z = {
        "i": i,
        "config": c,
        "rows": vals.tolist(),
        "seconds": seconds,
        "gpu": float(
            np.loadtxt(R / f"gpu{i}.csv", delimiter=",", ndmin=2)[:, 0].mean()
        ),
    }
    assert np.isfinite(vals).all()
    np.savez_compressed(
        R / f"net{i}.npz",
        curve=curve.cpu().numpy(),
        **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
    )
    (R / f"fit{i}.json").write_text(json.dumps(z, indent=2))
    print(
        i,
        round(rank(z)[1], 4),
        round(seconds, 1),
        round(z["gpu"]),
        vals.round(3),
        flush=True,
    )


if __name__ == "__main__":
    t.set_default_device("cuda")
    dev = data(library_dev(), 192, 1270000)
    print("ready", flush=True)
    for line in [input()]:
        if line.strip() == "end":
            break
        run(*json.loads(line), dev)
