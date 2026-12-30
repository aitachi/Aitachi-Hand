"""Eight-path acquisition with a paired fallback. Unscreened learned rule and risk-limited alternative."""

from pathlib import Path
import numpy as np
import torch as t
from world8 import simulate

R = Path("runs")


def gather(seed, w, n, offset, shift):
    bank = t.arange(6, 9).repeat(3), t.arange(3).repeat_interleave(3), w
    batch = []
    for j in range(8):
        z = simulate(
            bank, n, seed * 100 + offset + j, 0.14 * (j % 2), 4 * (j // 2), shift
        )
        if j >= 2:
            assert t.equal(*z["f1"].unbind())
        batch.append(z)
    d = {k: t.cat([b[k] for b in batch], int(k == "f1")) for k in batch[0]}
    d["lag"] = t.arange(4).repeat_interleave(len(d["y"]) // 4)
    return d


def fit(x, y):
    return t.linalg.solve(x.T @ x + 0.5 * t.eye(x.shape[1]), x.T @ y)


def features(x):
    return t.cat([x, x.square(), t.ones_like(x[:, :1])], 1)


def route(d, theta=None):
    # no order first, causal innovations at 20. Compare buying then with substitution.
    l = t.nn.functional.one_hot(d["lag"], 4).float()
    a = features(t.cat([d["f1"][0], l], 1))
    b = features(t.cat([d["f0"], l], 1))
    y = d["y"] + 0.2 * d["ok"]
    if theta is None:
        late = fit(a, y[:, [3]] - y[:, [1]])
    else:
        late, early = theta
    use = ((a @ late).flatten() > 0.01) & (d["lag"] < 3)
    j = t.arange(len(y))
    skip = 1 + 2 * use.long()
    if theta is None:
        early = fit(b, (y[:, 5] - y[j, skip] + 0.01 * use)[:, None])
        return late, early
    return t.where((b @ early).flatten() > 0.01, 5, skip)


def stats(d, act):
    j = t.arange(len(act))
    dy = d["y"][j, act] - d["y"][:, 5]
    ds = d["ok"][j, act] - d["ok"][:, 5]
    save = (act < 2).float() - (act >= 6).float()

    def by(x):
        return x.view(4, 2, 3, -1).transpose(1, 2).flatten(2)

    loss = by((-dy).relu())
    return t.stack(
        [by(x).mean(2) for x in [dy + 0.01 * save, ds, save, (ds < 0).float()]]
        + [loss.topk(int(np.ceil(0.02 * loss.shape[2]))).values.mean(2)],
        2,
    )


def check(i):
    w = t.as_tensor(np.load(R / f"confirm{i}.npz")["adaptive_w"])
    theta = route(gather(i, w, 256, 6210000, False))
    val = gather(i, w, 512, 6220000, False)
    v = stats(val, route(val, theta))
    gate = (
        (v[:, :, 0] > 0) & (v[:, :, 1] >= 0) & (v[:, :, 2] > 0) & (v[:, :, 4] <= 0.15)
    )
    out = dict(
        gate=gate.cpu().numpy(),
        val=v.cpu().numpy(),
        late=theta[0].cpu().numpy(),
        early=theta[1].cpu().numpy(),
    )
    for shift in [0, 1]:
        d = gather(i, w, 1024, 6230000 + 10000 * shift, shift)
        a = route(d, theta)
        safe = t.where(gate[d["lag"], d["method"]], a, 5)
        for name, act in dict(
            adaptive=a,
            filtered=safe,
            skip=t.ones_like(a),
            plain=a - 1,
            late=t.full_like(a, 3),
        ).items():
            out[name + str(shift)] = stats(d, act).cpu().numpy()
    np.savez_compressed(R / f"sense{i}.npz", **out)


if __name__ == "__main__":
    t.set_default_device("cuda")
    for i in range(24):
        check(i)
