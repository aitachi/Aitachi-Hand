"""Exploratory independent calibration on SAC. Nothing here changes the primary screen."""

import sys

import numpy as np
from scipy.stats import beta

from bounds import ETA, write
from report import R, ci, tail


def generate():
    from evaluate import restore, sample
    from lock import verify
    from motors_new import load
    from train import decide, t

    t.set_default_device("cuda")
    net, c = restore(verify())
    motors = load()
    lib = tuple(v[motors[1] == 3] for v in motors)
    assert len(lib[0]) == 72
    records = []
    for d in [2, 3]:
        for l in [0, 1]:
            for i in range(33):
                seed = 650000 + d * 5000 + l * 1000 + i
                t.manual_seed(seed)
                pick = t.randint(72, (65536,))
                z = (
                    sample(tuple(x[pick] for x in lib), 1, seed + 200, d, l)
                    if i < 32
                    else sample(lib, 2048, seed + 200, d, l)
                )
                a = decide(net, z, c)
                if i == 32:
                    np.savez_compressed(
                        R / f"sac{d}{l}.npz",
                        raw=a.cpu().numpy(),
                        **{k: z[k].cpu().numpy() for k in ("y", "hit", "ok")},
                    )
                    continue
                for action in [a, a.clamp_max(2)] if d == 2 else [a]:
                    ix = t.arange(len(a))
                    dy = z["y"][ix, action].double() - z["y"][:, 2]
                    ds = z["ok"][ix, action] - z["ok"][:, 2]
                    u = t.stack(
                        [
                            dy
                            + 0.01 * ((action == 0).double() - (action == 3).double()),
                            *[(-dy - e).relu() for e in ETA],
                        ],
                        1,
                    )
                    b = t.stack(
                        [t.ones_like(a), ds < 0, ds > 0, action == 3, action == 0], 1
                    )
                    x = t.cat((b, u, u.square()), 1)
                    records.append(
                        t.zeros(2, 15, dtype=t.float64)
                        .index_add_(0, z["hit"].long(), x)
                        .cpu()
                        .numpy()
                    )
            print(d, l, flush=True)
    np.save(R / "sac_counts.npy", np.array(records))


def analyze():
    a = np.load(R / "sac_counts.npy")
    x = np.concatenate(
        (
            a[:128].reshape(2, 32, 2, 2, 15).sum(1).transpose(1, 0, 2, 3),
            a[128:].reshape(1, 2, 32, 2, 15).sum(2),
        )
    )
    eps = 0.05 / (12 * 9)
    n = x[..., 0]

    def lo(k):
        return np.where(k > 0, beta.ppf(eps, k, n - k + 1), 0)

    s = lo(x[..., 2]) + lo(n - x[..., 1]) - 1
    b = lo(x[..., 4]) + lo(n - x[..., 3]) - 1
    m = n[..., None]
    mu = x[..., 5:10] / m
    var = (x[..., 10:] - mu**2 * m) / (m - 1)
    h = np.log(2 / eps)
    r = np.sqrt(2 * h * np.maximum(0, var) / m) + 7 * h * np.r_[2.02, 1 - ETA] / (
        3 * (m - 1)
    )
    g = mu[..., 0] - r[..., 0]
    cv = (ETA + (mu[..., 1:] + r[..., 1:]) / 0.02).min(-1)
    legal = (s >= 0) & (b > 0) & (g >= 0) & (cv <= 0.15)
    rows = []
    metrics = []
    for j, l, k in np.ndindex(n.shape):
        ix = (j, l, k)
        rows.append(
            {
                "delay": 8 if j < 2 else 12,
                "mode": "no_repeat" if j == 1 else "raw",
                "law": l,
                "load": k,
                "n": n[ix],
                "success": s[ix],
                "saving": b[ix],
                "gain": g[ix],
                "tail": cv[ix],
                "allowed": int(legal[j, :, k].all()),
            }
        )
    write("extension.csv", rows)
    for j, d in enumerate([2, 2, 3]):
        for l in (0, 1):
            with np.load(R / f"sac{d}{l}.npz") as z:
                a = z["raw"]
                if j == 1:
                    a = np.minimum(a, 2)
                active = legal[j].all(0)[z["hit"].astype(int)]
                a = np.where(active, a, 2)
                ix = np.arange(len(a))
                y = z["y"][ix, a].astype(float) - z["y"][:, 2]
                s = z["ok"][ix, a] - z["ok"][:, 2]
                saved = 1 - a % 2 - a // 2
                row = {
                    "delay": 4 * d,
                    "mode": "no_repeat" if j == 1 else "raw",
                    "law": l,
                    "n": len(a),
                    "active": active.mean(),
                    "cvar": 100 * tail(-y, np.ones(len(a))),
                }
                for name, v in [
                    ("gain", y + 0.01 * saved),
                    ("success", s),
                    ("saving", saved),
                ]:
                    row[name], row[name + "_lo"], row[name + "_hi"] = ci(
                        100 * v.astype(float).reshape(24, -1).mean(1)
                    )
                metrics.append(row)
    write("extension_test.csv", metrics)
    print(legal.all(1))


if __name__ == "__main__":
    if "generate" in sys.argv:
        generate()
    analyze()
