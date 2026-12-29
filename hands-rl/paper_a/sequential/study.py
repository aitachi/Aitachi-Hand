"""Fit just one paired value model. No sweep. Run from this directory."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

P = Path("runs")
C = 0.01
AGE = [0, 4, 8, 12, 16]


def read(name):
    with np.load(P / (name + ".npz")) as f:
        return {k: f[k] for k in f.files}


def features(d, tag, cfg):
    m, z, x, v, u = np.moveaxis(d[tag + "x"][..., :5].astype(float), 2, 0)
    shape = (len(m), 5, m.shape[-1])
    a = np.broadcast_to(np.arange(5)[None, :, None] / 4, shape)
    m, z, x, v, u = [np.broadcast_to(b[:, None, :], shape) for b in (m, z, x, v, u)]
    h = 1 - a
    gap = np.abs(np.abs(z) - np.abs(m))
    cols = [h * 0 + 1, abs(z), abs(m), gap, abs(x), abs(v), abs(u)]
    if cfg.get("age"):
        cols.append(h)
    if cfg.get("bins"):
        cols.extend([1.0 * (a == j / 4) for j in range(1, 5)])
    if cfg.get("post"):
        p = 0.07**2 + 0.05**2
        noise = 0.18**2
        k = p / (p + noise)
        sign = np.tanh(m * z / (p + noise) + 0.5 * np.log(0.55 / 0.45))
        mu = k * z + (1 - k) * m * sign
        var = k * noise + (1 - k) ** 2 * m * m * (1 - sign**2)
        if cfg.get("quad"):
            total = first = second = 0.0
            kn = 0.07**2 / (0.07**2 + noise)
            for a0 in np.linspace(-0.31, 0.31, 32):
                for sg, pr in [(1, 0.55), (-1, 0.45)]:
                    wt = pr * np.exp(
                        -0.5
                        * (
                            (m - a0) ** 2 / 0.05**2
                            + (z - sg * a0) ** 2 / (noise + 0.07**2)
                        )
                    )
                    loc = (sg * a0 * (1 - kn) + kn * z).clip(-0.4, 0.4)
                    total += wt
                    first += wt * loc
                    second += wt * (loc**2 + kn * noise)
            mu = first / total
            var = np.maximum(second / total - mu**2, 0.0)
        error = mu - np.clip(0.55 * z, -0.4, 0.4)
        risk = var + error**2 - 0.045**2
        if cfg.get("restricted"):
            cols = []
        cols.append(30 * risk)
        if cfg.get("cross"):
            cols.extend([10 * error * c for c in (x, v, u)])
        if cfg.get("jac"):
            w0, w1, w2, w3 = d["w"].astype(float).T[:, :, None, None]
            gx = (1 - u * u) * (w0 + 2 * abs(x) * w2)
            gv = (1 - u * u) * (w1 + 2 * abs(v) * w3)
            cols.extend([gx, gv, gx * risk * 30, gv * risk * 30])
        if cfg.get("gain"):
            for g in d["w"].T[:2]:
                cols.append(risk * 30 * g[:, None, None])
        if cfg.get("id"):
            slopes = d[tag + "x"][..., 5:].astype(float)
            beta = slopes[:, None, :, 0].clip(0.5, 6) / 3
            cols.append(30 * risk * beta**2)
            if cfg.get("prop"):
                force = beta * 3
                stiff = slopes[:, None, :, 1].clip(-5, 1)
                damp = slopes[:, None, :, 2].clip(-2, 0.2)
                x0, v0 = x, v
                jx = jv = rx = rv = 0.0
                w0, w1, w2, w3 = d["w"].astype(float).T[:, :, None, None]
                for l in range(16):
                    u0 = np.tanh(
                        x0 * w0 + v0 * w1 + x0 * abs(x0) * w2 + v0 * abs(v0) * w3
                    )
                    sx = stiff + force * (1 - u0 * u0) * (w0 + 2 * abs(x0) * w2)
                    sv = damp + force * (1 - u0 * u0) * (w1 + 2 * abs(v0) * w3)
                    v0 = v0 + 0.08 * (stiff * x0 + damp * v0 + force * u0)
                    x0 = x0 + 0.08 * v0
                    rv = rv + 0.08 * (sx * rx + sv * rv + force)
                    rx = rx + 0.08 * rv
                    jv = jv + 0.08 * (sx * jx + sv * jv + force * (l >= a * 16))
                    jx = jx + 0.08 * jv
                norm = jx**2 + 0.18 * jv**2
                residual = 2 * (x0 * jx + 0.18 * v0 * jv) * error
                bridge = (2 * (rx * jx + 0.18 * rv * jv) - norm) * (var + error**2)
                penalty = norm * 0.045**2
                est = (residual + bridge - penalty) / 0.06
                if cfg.get("only"):
                    cols = [h * 0 + 1]
                if cfg.get("terms"):
                    cols.extend([residual * 100, bridge * 100, penalty * 100])
                else:
                    cols.append(est.clip(-1, 1) * 10)
    if cfg.get("split"):
        cols = [c * (a == j / 4) for j in range(4) for c in cols]
    return np.stack(cols, -1)


def fit(d, cfg):
    f = features(d, "", cfg)
    y = d["y"][..., 1] - d["y"][..., 0]
    z = f.reshape(-1, f.shape[-1])
    if cfg.get("robust"):

        def subset(t):
            return {
                k: v[d["task"] != t]
                for k, v in d.items()
                if k in ["x", "w", "task", "y"]
            }

        return np.stack(
            [fit(subset(t), dict(cfg, robust=False)) for t in np.unique(d["task"])], 1
        )
    w = np.linalg.solve(
        z.T @ z + np.eye(z.shape[1]) * cfg.get("reg", 1), z.T @ y.ravel()
    )
    if cfg.get("boundary"):
        prediction = z @ w
        if cfg.get("honest"):
            groups = np.repeat(np.arange(f.shape[0]) % 3, f.shape[1] * f.shape[2])
            for group in range(3):
                sel = groups != group
                train = z[sel]
                coef = np.linalg.solve(
                    train.T @ train + np.eye(z.shape[1]) * cfg.get("reg", 1),
                    train.T @ y.ravel()[sel],
                )
                prediction[~sel] = z[~sel] @ coef
        weights = 1 + cfg["boundary"] * np.exp(-abs(prediction - C) / 0.01)
        w = np.linalg.solve(
            (z.T * weights) @ z + np.eye(z.shape[1]) * cfg.get("reg", 1),
            z.T @ (weights * y.ravel()),
        )
    return w


def predict(d, tag, cfg, w):
    f = features(d, tag, cfg)
    score = f @ w
    if cfg.get("robust"):
        score = np.median(score, axis=-1) if cfg["robust"] == 2 else score.max(-1)
    if cfg.get("expiry"):
        score[:, -1] = 0
    return score


def assess(d, tag, cfg, w):
    y = d[tag + "y"].astype(float)
    s = d[tag + "success"].astype(float)
    pred = predict(d, tag, cfg, w)
    q = (pred > C).astype(float)
    y0, y1, naive, null = np.moveaxis(y, -1, 0)
    gain = y1 - y0
    net = y0 + q * (gain - C)
    random = y0 + q.mean(2, keepdims=True) * (gain - C)
    success = s[..., 0] + q * (s[..., 1] - s[..., 0])
    return {
        "net": net,
        "always": y1 - C,
        "never": y0,
        "matched": random,
        "blind": naive - C,
        "zero": null,
        "buy": q,
        "success": success,
        "success_all": s[..., 1],
        "success_none": s[..., 0],
        "mse": (pred - gain) ** 2,
        "oracle": np.maximum(y0, y1 - C),
    }


def stats(x):
    mu = x.mean()
    half = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(v) for v in (mu, mu - half, mu + half)]


def summary(d, vals):
    tasks = np.unique(d["task"])
    rows = []
    for name, mask, j in [
        ("all", d["task"] >= 0, slice(None)),
        *[(f"age{x}", d["task"] >= 0, i) for i, x in enumerate(AGE)],
        *[(f"task{x}", d["task"] == x, slice(None)) for x in tasks],
    ]:
        n = len(tasks) if not name.startswith("task") else 1
        a = {
            k: v[mask, j].reshape(n, mask.sum() // n, -1).mean((0, 2))
            for k, v in vals.items()
        }
        row = dict(group=name, **{k: v.mean() for k, v in a.items()})
        for k in ["always", "never", "matched", "blind"]:
            row["d_" + k], row["lo_" + k], row["hi_" + k] = stats(a["net"] - a[k])
        rows.append(row)
    return rows


def write(path, rows):
    with open(path, "w", newline="") as h:
        wr = csv.DictWriter(h, rows[0].keys(), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def run(i, cfg):
    assert 1 <= i <= 20
    if i > 1:
        assert (P / f"review{i - 1}.md").exists()
    assert not (P / f"review{i}.md").exists()
    d = read("fit" + str(i))
    assert int(d["iteration"]) == i and str(d["block"]) == "fit"
    test = read("dev" if i <= 10 else "telemetry")
    w = fit(d, cfg)
    np.save(P / f"w{i}.npy", w)
    rows = summary(test, assess(test, "", cfg, w))
    write(P / f"score{i}.csv", rows)
    (P / f"cfg{i}.json").write_text(
        json.dumps(cfg, sort_keys=True) + "\n", newline="\n"
    )
    print("R", i, "controller", d["curve"][:, [0, -1]].mean(0))
    for k in [
        "net",
        "buy",
        "success",
        "d_always",
        "d_never",
        "d_matched",
        "d_blind",
        "mse",
    ]:
        print(
            k,
            *[
                round(x[k] * 100, 4)
                for x in (rows if k in ("buy", "d_always", "d_matched") else rows[:1])
            ],
        )
    print(
        "CI",
        *[
            round(rows[0][k] * 100, 4)
            for k in ["lo_always", "hi_always", "lo_matched", "hi_matched"]
        ],
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), json.loads(sys.argv[2]))
