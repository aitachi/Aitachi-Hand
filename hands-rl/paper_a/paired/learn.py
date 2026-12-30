"""Paired full-action expectation versus sampled gradients on the same finite tree."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch as t

from world8 import simulate

R = Path("runs")
NAMES = ["ppo", "a2c", "trpo", "sac", "td3"]


def lib(label):
    with np.load(Path("input") / (label + ".npz")) as z:
        return tuple(t.as_tensor(z[k]) for k in ("task", "method", "w"))


def make(library, n, seed, shift=False):
    batch = []
    for i in range(8):
        z = simulate(library, n, seed + i, 0.14 * (i % 2), 4 * (i // 2), shift)
        z["lag"] = t.full_like(z["method"], i // 2)
        if i >= 2:
            assert t.equal(*z["f1"].unbind())
        if i >= 6:
            assert t.equal(z["y"][:, :2], z["y"][:, 2:4]) and t.equal(
                z["y"][:, 4:6], z["y"][:, 6:]
            )
        batch.append(z)
    return {k: t.cat([z[k] for z in batch], int(k == "f1")) for k in batch[0]}


def network(c):
    w = c.get("width", 64)
    return t.nn.ModuleList(
        [
            t.nn.Sequential(t.nn.Linear(j, w), t.nn.SiLU(), t.nn.Linear(w, k))
            for j, k in [(11, 20), (23, 80)]
        ]
    )


def policy(net, d, c, ix=slice(None)):
    lag = d["lag"][ix]
    key = d["method"][ix] + 5 * lag
    x = d["f0"][ix]
    y = d["f1"][:, ix]
    if c.get("blind"):
        y = y.clone()
        y[:, :, [11, 12, 13, 16, 17, 20, 21]] = 0
    y = t.cat([y, t.arange(2, dtype=y.dtype)[:, None, None].expand(2, len(key), 1)], 2)
    a = net[0](x).gather(1, key[:, None])[:, 0]
    b = (
        net[1](y)
        .view(2, -1, 20, 4)
        .gather(2, key[None, :, None, None].expand(2, -1, 1, 4))
        .squeeze(2)
    )
    b[:, :, 2:] = b[:, :, 2:].masked_fill(lag[None, :, None] == 3, -100.0)
    if c.get("single"):
        b[1, :, 2:] = -100.0
    if c.get("plain"):
        b[:, :, 1::2] = -100.0
    return a, b


@t.no_grad()
def actions(net, d, c):
    a, b = policy(net, d, c)
    first = (a > c.get("cut", 0)).long()
    k = t.arange(len(a))
    branch = b[first, k]
    joint = first * 4 + branch.argmax(1)
    late = branch[:, :2].argmax(1)
    cap = t.where(first.bool(), 4 + late, joint)
    forced = 4 + b[1, :, :2].argmax(1)
    return t.stack([joint, cap, cap | 1, t.ones_like(joint), forced], 1)


def values(d):
    y = d["y"] - d["y"][:, 4:5]
    s = d["ok"] - d["ok"][:, 4:5]
    save = t.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0])
    return y, s, save


def fit(label, c, seed, samples=0):
    d = make(lib(label), c["n"], 2100000 + seed * 20)
    t.manual_seed(2200000 + seed)
    net = network(c)
    opt = t.optim.Adam(net.parameters(), lr=c.get("lr", 0.012))
    dy, ds, save = values(d)
    reward = (
        dy
        + c.get("price", 0.01) * save
        + c.get("success", 0.2) * ds
        - c.get("harm", 0.1) * (-ds).relu()
        - c.get("risk", 0.2) * (-dy - 0.04).relu()
    )
    trace = []
    for j in range(c["epochs"]):
        t.manual_seed(3000000 + seed * 1000 + j)
        ix = t.randint(len(dy), (c.get("batch", 32768),))
        a, b = policy(net, d, c, ix)
        p = a.sigmoid()
        prob = (
            (t.stack([1 - p, p])[:, :, None] * b.softmax(2))
            .transpose(0, 1)
            .reshape(-1, 8)
        )
        lp = prob.clamp_min(1e-20).log()
        ent = -(prob * lp).sum(1)
        gain = reward[ix]
        obj = (prob * gain).sum(1)
        if samples:
            idx = t.multinomial(prob.detach(), samples, replacement=True)
            score = (lp.gather(1, idx) * gain.gather(1, idx)).mean(1)
        else:
            score = obj
        opt.zero_grad()
        (-100 * (score + c.get("entropy", 0.0006) * ent).mean()).backward()
        norm = t.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        trace.append(t.stack([obj.mean().detach(), ent.mean().detach(), norm]))
    return net, t.stack(trace)


@t.no_grad()
def metrics(d, act):
    dy, ds, save = values(d)
    k = t.arange(len(act))
    y = dy[k, act]
    s = ds[k, act]
    b = save[act]
    rows = []
    for i in range(-1, 5):
        m = (d["method"] == i) if i >= 0 else (d["method"] >= 0)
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
    return (t.stack(rows) * 100).cpu().numpy()


def rank(z):
    x = np.array(z["rows"])[1:4]
    return (
        int(((x[:, 0] > 0) & (x[:, 1] >= 0) & (x[:, 2] > 0)).sum()),
        x[:, 0].mean(),
        -z["i"],
    )


def save(name, net, trace):
    np.savez_compressed(
        R / f"{name}.npz",
        trace=trace.cpu().numpy(),
        **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
    )


def load(name, c):
    net = network(c)
    with np.load(R / f"{name}.npz") as z:
        net.load_state_dict({k: t.as_tensor(z[k]) for k in net.state_dict()})
    return net


def run(i, c, dev):
    assert 1 <= i <= 20 and not (R / f"fit{i}.json").exists()
    assert i == 1 or (R / f"review{i - 1}.md").exists()
    with open(R / f"gpu{i}.csv", "w") as log:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            stdout=log,
        )
        start = time.perf_counter()
        try:
            net, trace = fit(f"fit{i}", c, i)
            t.cuda.synchronize()
        finally:
            proc.terminate()
            proc.wait()
    secs = time.perf_counter() - start
    x = metrics(dev, actions(net, dev, c)[:, 0])
    z = {
        "i": i,
        "config": c,
        "rows": x.tolist(),
        "seconds": secs,
        "gpu": np.loadtxt(R / f"gpu{i}.csv", ndmin=2, delimiter=",")[:, 0].mean(),
    }
    assert np.isfinite(x).all()
    save(f"net{i}", net, trace)
    (R / f"fit{i}.json").write_text(json.dumps(z, indent=2))
    print(
        i,
        round(rank(z)[1], 3),
        round(secs, 1),
        round(z["gpu"]),
        x[:4].round(3).tolist(),
        flush=True,
    )


if __name__ == "__main__":
    t.set_default_device("cuda")
    dev = make(lib("dev"), 128, 2450000)
    print("ready", flush=True)
    if not sys.flags.interactive:
        run(*json.loads(input()), dev)
