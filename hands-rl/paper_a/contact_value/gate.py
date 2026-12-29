"""Calibrate realized marginal packet gain on paired branches only."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

P = Path("runs")
METHODS = ["ppo", "a2c", "trpo", "sac", "td3"]
PRICE = 0.01


def read(name):
    with np.load(P / (name + ".npz"), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def inputs(d):
    return {k: d[k] for k in ("state", "history", "w")}


def features(d, c):
    m, z, x, v = d["state"].astype(float).transpose(2, 0, 1)
    h = d["history"].astype(float)
    u, b, j, p = d["w"].astype(float).T[:, :, None]
    motor = np.tanh(x * u + v * b + j * abs(x) * x + p * abs(v) * v)
    one = np.ones_like(x)
    base = [one, abs(m), abs(z), abs(abs(m) - abs(z)), abs(x), abs(v), abs(motor)]
    if c.get("slope"):
        base.extend([one * u, one * b, one * j, one * p])
    load = abs(h[..., 4])
    jump = abs(np.diff(h[..., 3], axis=-1))
    peak = np.log1p(load.max(-1))
    recent = np.log1p(load[..., -5:].max(-1))
    impulse = np.log1p(jump[..., -5:].max(-1))
    if c.get("load"):
        base.extend([peak, recent, impulse, (load[..., -5:] > 0.25).mean(-1)])
    noise = 0.18**2
    tau = 0.05**2 + 0.07**2
    K = tau / (noise + tau)
    sign = np.tanh(m * z / (noise + tau) + 0.5 * np.log(0.55 / 0.45))
    mu = K * z + (1 - K) * m * sign
    var = K * noise + (1 - K) ** 2 * m * m * (1 - sign**2)
    residual = mu - np.clip(0.55 * z, -0.4, 0.4)
    risk = 30 * (var + residual**2 - 0.045**2)
    if c.get("risk"):
        base.extend([risk, 10 * residual * x, 10 * residual * v, 10 * residual * motor])
    if c.get("cross"):
        base.extend([risk * u, risk * b, risk * peak, risk * recent, risk * impulse])
    if c.get("strength"):
        for edge in [0.75, 2.5]:
            scale = 1 / (1 + np.exp(np.clip(6 * (u + edge), -30, 30)))
            base.extend(
                [
                    scale * feature
                    for feature in [
                        one,
                        risk,
                        10 * residual * x,
                        10 * residual * v,
                        abs(x),
                        abs(v),
                    ]
                ]
            )
    if c.get("physical"):
        design = h[..., :3]
        accel = h[..., 3]
        X = design - design.mean(-2, keepdims=True)
        Y = accel - accel.mean(-1, keepdims=True)
        Xt = X.swapaxes(-1, -2)
        coef = np.linalg.solve(Xt @ X + 0.02 * np.eye(3), Xt @ Y[..., None])[..., 0]
        innovation = Y - (X * coef[..., None, :]).sum(-1)
        err = np.log1p(np.sqrt((innovation**2).mean(-1)))
        tail = np.log1p(abs(innovation[..., -5:]).max(-1))
        gain = coef[..., 2].clip(0.5, 6) / 3
        base.extend([err, tail, gain, gain**2 * risk, tail * risk, err * abs(x)])
        if c.get("change"):
            early = design[..., :8, :]
            A = early - early.mean(-2, keepdims=True)
            B = accel[..., :8] - accel[..., :8].mean(-1, keepdims=True)
            T = A.swapaxes(-1, -2)
            beta = np.linalg.solve(T @ A + 0.02 * np.eye(3), T @ B[..., None])[..., 0]
            past = accel[..., :8].mean(-1, keepdims=True)
            out = (
                accel[..., 8:]
                - past
                - (
                    (design[..., 8:, :] - early.mean(-2, keepdims=True))
                    * beta[..., None, :]
                ).sum(-1)
            )
            drift = np.log1p(abs(out).max(-1))
            bias = np.arcsinh(out[..., -4:].mean(-1))
            base.extend(
                [drift, abs(bias), drift * risk, drift * u, bias * residual, bias * x]
            )
    if c.get("saturate"):
        decay = np.exp(-(x * x + 0.18 * v * v) / 0.06)
        base.extend(
            [
                decay,
                decay * risk,
                10 * decay * residual * x,
                10 * decay * residual * v,
                10 * decay * residual * motor,
                decay * peak,
                decay * impulse,
            ]
        )
    if c.get("orient"):
        impulse_signed = np.arcsinh(h[..., 4].mean(-1))
        recent_signed = np.arcsinh(h[..., -5:, 4].mean(-1))
        reverse = np.maximum(0, -v * h[..., -5, 1])
        base.extend(
            [
                impulse_signed * residual * 10,
                recent_signed * residual * 10,
                reverse.clip(0, 1),
                impulse_signed * x,
                recent_signed * v,
                abs(recent_signed) * risk,
            ]
        )
    return np.stack(base, -1)


def fit(d, c):
    if c.get("blend"):
        return np.vstack([fit(d, dict(c, blend=False, binscore=k)) for k in (8, 12)])
    a = features(inputs(d), c)
    g = (d["y"][:, :4, :, 1].astype(float) - d["y"][:, :4, :, 0]).transpose(0, 2, 1)
    a = a.reshape(-1, a.shape[-1])
    g = g.reshape(-1, 4)
    reg = c.get("reg", 1) * np.eye(a.shape[1])
    reg[0, 0] = 0.00001
    if c.get("cal"):
        keys = np.repeat(np.arange(len(d["w"])) % 3, d["y"].shape[2])
        pred = np.empty_like(g)
        for group in range(3):
            k = keys != group
            pred[~k] = a[~k] @ np.linalg.solve(a[k].T @ a[k] + reg, a[k].T @ g[k])
        strata = np.repeat(np.digitize(-d["w"][:, 0], [0.75, 2.5]), d["y"].shape[2])
        if c["cal"] >= 7:
            bins = c.get("binscore", 12)
            lookup = []
            for group in range(3):
                mask = strata == group
                pred0 = pred[mask]
                y0 = g[mask]
                order = pred0.argsort(0)
                centers = np.array(
                    [
                        a.mean(0)
                        for a in np.array_split(
                            np.take_along_axis(pred0, order, 0), bins, axis=0
                        )
                    ]
                )
                values = np.array(
                    [
                        a.mean(0)
                        for a in np.array_split(
                            np.take_along_axis(y0, order, 0), bins, axis=0
                        )
                    ]
                )
                for j in range(4):
                    from scipy.optimize import isotonic_regression

                    values[:, j] = isotonic_regression(values[:, j]).x
                lookup.extend([centers, values])
            return np.vstack([np.linalg.solve(a.T @ a + reg, a.T @ g), *lookup])
        if c["cal"] == 6:
            factors = []
            shifts = []
            for group in range(3):
                mask = strata == group
                p = pred[mask]
                y = g[mask]
                centered = p - p.mean(0)
                factor = ((centered * (y - y.mean(0))).sum(0) + 0.1) / (
                    (centered**2).sum(0) + 0.1
                )
                factors.append(factor.clip(0.05, 2))
                shifts.append(y.mean(0) - p.mean(0) * factors[-1])
            return np.vstack([np.linalg.solve(a.T @ a + reg, a.T @ g), factors, shifts])
        offsets = []
        for group in range(3):
            mask = strata == group
            selected = pred[mask] < PRICE
            err = ((g[mask] - pred[mask]) * selected).sum(0) / (20 + selected.sum(0))
            if c["cal"] >= 2:
                grid = np.array(
                    [
                        -2,
                        -0.06,
                        -0.03,
                        -0.015,
                        -0.005,
                        0,
                        0.005,
                        0.01,
                        0.015,
                        0.02,
                        0.03,
                        0.05,
                        0.08,
                        0.15,
                        2.0,
                    ]
                )
                benefit = (pred[mask, None, :] < grid[None, :, None]) * (
                    PRICE - g[mask, None, :]
                )
                objective = benefit.mean(0)
                if c["cal"] >= 3:
                    n = d["state"].shape[1]
                    cluster = benefit.reshape(-1, n, len(grid), 4).mean(1)
                    objective -= cluster.std(0) / np.sqrt(max(1, len(cluster) - 1))
                if c["cal"] >= 4:
                    source = np.repeat(d["task"], d["state"].shape[1])[mask]
                    worst = np.minimum.reduce(
                        [benefit[source == t].mean(0) for t in np.unique(source)]
                    )
                    if c["cal"] == 4:
                        objective = np.where(worst >= -1.0e-12, objective, -np.inf)
                    else:
                        objective += 0.25 * np.minimum(worst, 0)
                err = PRICE - grid[objective.argmax(0)]
            offsets.append(err)
        return np.vstack([np.linalg.solve(a.T @ a + reg, a.T @ g), offsets])
    if c.get("margin"):
        keys = np.repeat(d["task"], d["y"].shape[2])

        def part(mask):
            return np.linalg.solve(a[mask].T @ a[mask] + reg, a[mask].T @ g[mask])

        return np.stack([part(keys != t) for t in np.unique(keys)])
    return np.linalg.solve(a.T @ a + reg, a.T @ g)


def forecast(d, c, w):
    if c.get("blend"):
        split = (len(w) - 120) // 2 + 48
        return 0.5 * (
            forecast(d, dict(c, blend=False, binscore=8), w[:split])
            + forecast(d, dict(c, blend=False, binscore=12), w[split:])
        )
    if c.get("cal"):
        idx = np.digitize(-d["w"][:, 0], [0.75, 2.5])
        if c["cal"] >= 7:
            bins = c.get("binscore", 12)
            lookup = w[-6 * bins :].reshape(3, 2, bins, 4)
            score = features(inputs(d), c) @ w[: -6 * bins]
            for g in range(3):
                for j in range(4):
                    score[idx == g, :, j] = np.interp(
                        score[idx == g, :, j], lookup[g, 0, :, j], lookup[g, 1, :, j]
                    )
        elif c["cal"] == 6:
            score = (features(inputs(d), c) @ w[:-6]) * w[-6:-3][idx, None, :] + w[-3:][
                idx, None, :
            ]
        else:
            score = features(inputs(d), c) @ w[:-3] + w[-3:][idx, None, :]
    elif c.get("margin"):
        f = features(inputs(d), c)
        votes = np.stack([f @ u for u in w])
        score = votes.mean(0) + c["margin"] * votes.std(0)
    else:
        score = features(inputs(d), c) @ w
    return np.clip(score, -1, 1).transpose(0, 2, 1)


def groups(d):
    allmask = np.ones_like(d["hit"], bool)
    yield "all", allmask
    for j, method in enumerate(METHODS):
        yield method, allmask & (d["method"][:, None] == j)
    for j in np.unique(d["task"]):
        yield "plant" + str(j), allmask & (d["task"][:, None] == j)
    for timing in (99, 11, 18):
        yield "switch" + str(timing), d["when"] == timing
    yield "contact", d["hit"]
    yield "free", ~d["hit"]


def metrics(d, c, w, price=PRICE):
    y = d["y"][:, :4].astype(float)
    pred = forecast(d, c, w)
    gain = y[..., 1] - y[..., 0]
    q = pred > price
    net = y[..., 0] + q * (gain - price)
    expiry = y[..., 1] - price
    blind = y[..., 2] - price
    random = y[..., 0] + q.mean(-1, keepdims=True) * (gain - price)
    raw = d["ok"][:, :4]
    success = np.where(q, raw[..., 1], raw[..., 0])
    return {
        "pred": pred,
        "gain": gain,
        "buy": q,
        "net": net,
        "expiry": expiry,
        "blind": blind,
        "random": random,
        "never": y[..., 0],
        "success": success,
        "success_all": raw[..., 1],
        "diff": net - expiry,
        "timing": net - random,
        "mse": (gain - pred) ** 2,
    }


def summarize(d, val):
    rows = []
    masks = [
        (name, np.broadcast_to(mask[:, None, :], val["net"].shape))
        for name, mask in groups(d)
    ]
    masks.extend(
        (
            f"age{4 * i}",
            np.broadcast_to(np.arange(4)[None, :, None] == i, val["net"].shape),
        )
        for i in range(4)
    )
    for name, mask in masks:
        if not mask.any():
            continue
        skip = mask & ~val["buy"]
        row = dict(
            group=name,
            n=mask.sum(),
            skips=skip.sum(),
            **{k: v[mask].mean() for k, v in val.items()},
        )
        for k in ["gain", "pred"]:
            row["skip_" + k] = val[k][skip].mean() if skip.any() else ""
        assert np.isclose(row["diff"], (val["net"][mask] - val["expiry"][mask]).mean())
        rows.append(row)
    return rows


def write(name, rows):
    with open(name, "w", newline="") as f:
        z = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        z.writeheader()
        z.writerows(rows)


def run(i, c):
    assert 1 <= i <= 20 and not (P / f"review{i}.md").exists()
    if i > 1:
        assert (P / f"review{i - 1}.md").exists()
    d = read("fit" + str(i))
    dev = read("dev0")
    assert (d["seed"] == 6100 + i).all() and (dev["seed"] == 6200).all()
    w = fit(d, c)
    np.save(P / f"gate{i}.npy", w)
    (P / f"config{i}.json").write_text(
        json.dumps(c, sort_keys=True) + "\n", newline="\n"
    )
    rows = summarize(dev, metrics(dev, c, w))
    write(P / f"audit{i}.csv", rows)
    r = rows[0]
    info = json.loads(str(d["meta"]))
    print(
        i,
        "GPU",
        round(info["avg"], 1),
        info["median"],
        "net/buy/skip est/actual/ranking",
        *[
            round(float(r[k] or 0) * 100, 4)
            for k in ["net", "buy", "skip_pred", "skip_gain", "timing"]
        ],
    )
    print(
        "vs expiry: all PPO A2C TRPO SAC TD3 brake buffer static early late contact free age0 4 8 12"
    )
    print(*[round(row["diff"] * 100, 4) for row in rows])
    print("skip%", *[round(row["skips"] * 100 / row["n"], 2) for row in rows])
    print(
        "reward change",
        np.round((d["curve"][:, -1] - d["curve"][:, 0]).reshape(5, -1).mean(1), 3),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), json.loads(sys.argv[2]))
