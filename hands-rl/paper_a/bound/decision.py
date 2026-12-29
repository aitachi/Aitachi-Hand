"""Risk screening by observed strata. No test labels or hidden events in key()."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contact_value"))
from gate import METHODS, write

R = Path("runs")
OLD = Path("../contact_value/runs")


def read(p):
    with np.load(p) as d:
        return dict(d)


def key(d, c):
    m, z, x, v = d["state"].astype(float).transpose(2, 0, 1)
    h = d["history"].astype(float)
    w = -d["w"][:, 0, None]
    tau = 0.05**2 + 0.07**2
    a = tau + 0.18**2
    k = tau / a
    s = np.tanh(m * z / a + 0.5 * np.log(0.55 / 0.45))
    mu = k * z + (1 - k) * m * s
    pilot = np.clip(0.55 * z, -0.4, 0.4)
    risk = k * 0.18**2 + (1 - k) ** 2 * m * m * (1 - s * s) + (mu - pilot) ** 2
    energy = x * x + 0.18 * v * v
    levels = [
        (w, c.get("gain", [1, 1.7, 3])),
        (risk, c.get("risk", [0.009, 0.016, 0.03])),
        (energy, c.get("state", [0.004, 0.04])),
    ]
    if c.get("load"):
        levels.append((abs(h[..., 4]).max(-1), c["load"]))
    if c.get("family"):
        levels = levels[1:]
    idx = d["method"][:, None] if c.get("family") else 0
    for t, cuts in levels:
        idx = idx * (len(cuts) + 1) + np.digitize(t, cuts)
    if c.get("proxy"):
        # Linear response to unit residual before and after delivery
        mass = c.get("mass", 1.0)
        a1 = 3 * w + c.get("spring", 0.7)
        a2 = -3 * d["w"][:, 1, None] + 0.4
        if c.get("nonlinear"):
            a1 = a1 - 3 * d["w"][:, 2, None] * abs(x)
            a2 = a2 - 3 * d["w"][:, 3, None] * abs(v)
        X, V = x, v
        tx, tv = 0.0, 0.0
        px, pv = 0.0, 0.0
        for j in range(16):
            V = V - 0.08 / mass * (a1 * X + a2 * V)
            X = X + 0.08 * V
            tv = tv + 0.08 / mass * (3 - a1 * tx - a2 * tv)
            tx = tx + 0.08 * tv
            pv = pv + 0.08 / mass * (
                3 * (j >= np.arange(4)[None, :, None] * 4)
                - a1[:, None, :] * px
                - a2[:, None, :] * pv
            )
            px = px + 0.08 * pv

        def loss(delta):
            rx = tx[:, None, :] - delta * px
            rv = tv[:, None, :] - delta * pv
            return (
                (X * X + 0.18 * V * V)[:, None, :]
                + 2
                * (mu - pilot)[:, None, :]
                * (X[:, None, :] * rx + 0.18 * V[:, None, :] * rv)
                + risk[:, None, :] * (rx**2 + 0.18 * rv**2)
                + delta * 0.045**2 * (px**2 + 0.18 * pv**2)
            )

        score = np.exp(-loss(1) / 0.06) - np.exp(-loss(0) / 0.06)
        if c.get("gauss"):

            def utility(buy, center=mu, variance=None):
                rx = tx[:, None, :] - buy * px
                rv = tv[:, None, :] - buy * pv
                ex = X[:, None, :] + (center - pilot)[:, None, :] * rx
                ev = V[:, None, :] + (center - pilot)[:, None, :] * rv
                var = (risk - (mu - pilot) ** 2)[:, None, :]
                if variance is not None:
                    var = variance
                xx = 1 + (var * rx**2 + buy * 0.045**2 * px**2) / 0.03
                vv = 1 + 0.18 * (var * rv**2 + buy * 0.045**2 * pv**2) / 0.03
                xv = (var * rx * rv + buy * 0.045**2 * px * pv) / 0.03
                det = xx * vv - 0.18 * xv**2
                return np.exp(
                    -(vv * ex**2 + 0.18 * xx * ev**2 - 0.36 * xv * ex * ev)
                    / (0.06 * det)
                ) / np.sqrt(det)

            score = utility(1) - utility(0)
            if c.get("mixture"):
                score = 0.0
                for sign in (-1, 1):
                    center = k * z + (1 - k) * m * sign
                    score = score + (0.5 + 0.5 * s * sign)[:, None, :] * (
                        utility(1, center, k * 0.18**2)
                        - utility(0, center, k * 0.18**2)
                    )
        if c.get("raw"):
            return score
        if "spread" in c:
            low, high = [key(d, {**c, "mass": v, "raw": 1}) for v in (0.8, 1.5)]
            score = (low + high) / 2 + c["spread"] * abs(low - high) / 2
        idx = d["method"][:, None, None] * (len(c["proxy"]) + 1) + np.digitize(
            score, c["proxy"]
        )
        if "share" in c:
            boundary = np.searchsorted(c["proxy"], c["share"], side="right")
            idx = np.where(
                np.digitize(score, c["proxy"]) < boundary,
                idx % (len(c["proxy"]) + 1),
                idx,
            )
        if c.get("adapt"):
            idx = idx * 2 + (np.max(abs(h[:, :, -5:, 4]), axis=-1)[:, None, :] > 0.3)
        ages = np.arange(4)
        if c.get("pool"):
            ages = np.array([0, 0, 2, 3])
        return idx * 4 + ages[None, :, None]
    return idx[:, None, :] * 4 + np.arange(4)[None, :, None]


def labels(d):
    y = d["y"][:, :4].astype(float)
    ok = d["ok"][:, :4].astype(float)
    return y[..., 1] - y[..., 0], ok[..., 1] - ok[..., 0]


def fit(d, c):
    group = key(d, c).ravel()
    count = np.bincount(group)
    out = [count]
    for target in labels(d):

        def sums(val):
            return np.bincount(group, weights=val.ravel(), minlength=len(count))

        n = count.clip(1)
        avg = sums(target) / n
        var = (sums(target**2) / n - avg**2).clip(0)
        err = np.sqrt(var / n)
        if c.get("cluster"):
            ss = np.zeros_like(err)
            ns = np.zeros_like(err)
            for j in np.unique(d["task"]):
                sel = (d["task"] == j)[:, None, None]
                nc = sums(np.broadcast_to(sel, target.shape).astype(float))
                ns += nc > 0
                ss += (sums(target * sel) - nc * avg) ** 2
            between = np.sqrt(ss * ns / (ns - 1).clip(1)) / n
            err = np.maximum(err, c["cluster"] * between)
            err[ns < c.get("support", 2)] = np.inf
        out.extend([avg, err, sums(target > 0)])
    return np.stack(out, 1)


def decide(d, c, table):
    g = key(d, c)
    n, m, se, _, r, sr, _harm = np.vstack([table, np.zeros(7)])[
        np.minimum(g, len(table))
    ].transpose(3, 0, 1, 2)
    bound = m + c.get("z", 1.645) * se
    limit = r + c.get("s", 1.645) * sr
    skip = (n >= c.get("n", 40)) & (bound < 0.01) & (limit <= 0)
    if "protect" in c:
        x, v = d["state"][..., 2:].transpose(2, 0, 1)
        skip &= (d["method"][:, None, None] > 1) | (
            (x * x + 0.18 * v * v)[:, None, :] < c["protect"]
        )
    return skip, m, bound, limit


def stats(d, c, t):
    g, b = labels(d)
    skip, m, u, _l = decide(d, c, t)
    rows = []
    for name, mask in [
        ("all", np.ones_like(skip)),
        *[
            (k, np.broadcast_to((d["method"] == i)[:, None, None], skip.shape))
            for i, k in enumerate(METHODS)
        ],
        ("contact", np.broadcast_to(d["hit"][:, None, :], skip.shape)),
        ("late", np.broadcast_to((d["when"] == 18)[:, None, :], skip.shape)),
    ]:
        a = skip & mask
        n = int(mask.sum())
        rows.append(
            {
                "group": name,
                "n": n,
                "skip": a.sum() / n,
                "net": ((0.01 - g) * a).sum() / n,
                "success": -(b * a).sum() / n,
                "harm": int((a & (b > 0)).sum()),
                "rescue": int((a & (b < 0)).sum()),
                "bias": (g - m)[a].mean() if a.any() else "",
                "excess": (g - u)[a].mean() if a.any() else "",
            }
        )
    return rows


def report(i, c):
    assert not (R / f"review{i}.md").exists()
    d = read(R / f"fit{i}.npz")
    assert (d["seed"] == 8100 + i).all()
    t = fit(d, c)
    np.save(R / f"table{i}.npy", t)
    (R / f"config{i}.json").write_text(json.dumps(c))
    rows = stats(read(OLD / "dev0.npz"), c, t)
    write(R / f"score{i}.csv", rows)
    print("skip%, net, success pp, harm, rescue, bias, excess")
    for r in rows:
        print(
            r["group"],
            *[
                round(v * 100, 4) if k not in ("harm", "rescue") and v != "" else v
                for k, v in list(r.items())[2:]
            ],
        )


if __name__ == "__main__":
    report(int(sys.argv[1]), json.loads(sys.argv[2]))
