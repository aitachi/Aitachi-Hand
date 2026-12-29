"""Paired evaluation. Marginalize the deployment coin exactly, including tail mass."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import t

from inference import NAMES, POL, certify, write

R = Path("runs")
SCREENS = ["old", "fixed", "marginal", "sign", "binary", "joint"]
MODELS = (
    SCREENS
    + POL
    + [
        "previous",
        "raw",
        "timeless",
        "no_tail",
        "no_success",
        "no_error",
        "free",
        "early",
        "never",
        "late",
        "both",
    ]
)


def ci(x):
    r = t.ppf(0.975, 23) * np.std(x, ddof=1) / np.sqrt(24)
    return (x.mean(), x.mean() - r, x.mean() + r)


def tail(loss, prob):
    # Residual probability belongs to the reference atom at zero.
    keep = loss > 0
    a = loss[keep]
    order = np.argsort(-a)
    b = prob[keep][order]
    mass = 0.02 * len(loss)
    return (
        np.dot(a[order], np.minimum(b, np.maximum(0, mass - (np.cumsum(b) - b)))) / mass
    )


def report():
    configs = certify(np.load(R / "counts.npy"))
    panels = []
    for d in range(4):
        for law in range(2):
            with np.load(R / f"paired{d}{law}.npz") as f:
                z = dict(f)
            with np.load(R / f"legacy{d}{law}.npz") as old:
                assert hashlib.sha256(z["y"].tobytes()).hexdigest() == str(
                    old["digest"]
                )
                z["previous"] = old["a"]
            n = len(z["method"])
            assert n == 360 * 512
            z.update(
                delay=np.full(n, 4 * d),
                law=np.full(n, law),
                seed=np.repeat(np.arange(24), n // 24),
            )
            panels.append(z)
    z = {k: np.concatenate([a[k] for a in panels]) for k in panels[0]}
    N = len(z["method"])
    idx = np.arange(N)
    delay = z["delay"]
    cell = (delay // 4, z["method"] * 2 + z["hit"].astype(int))
    z.update(
        never=np.zeros_like(idx),
        early=np.full_like(idx, 2),
        late=(delay < 12).astype(int),
        both=2 + (delay < 12).astype(int),
        no_repeat=np.where(z["raw"] == 3, 2, z["raw"]),
    )
    probs = {}
    for j, name in enumerate(POL):
        z[name] = z["plans"][:, j]
    for name, (p, q) in configs.items():
        z[name] = z["plans"][idx, p[cell]]
        probs[name] = q[cell]
    rows = []
    blocks = []
    metrics = ["gain", "success", "saved", "lost", "rescued", "active", "repeat"]
    scopes = {
        "all": idx >= 0,
        **{f"d{d}": delay == d for d in range(0, 16, 4)},
        **{
            f"d{d}l{l}": (delay == d) & (z["law"] == l)
            for d in range(0, 16, 4)
            for l in range(2)
        },
        **{v: z["method"] == j for j, v in enumerate(NAMES)},
        **{
            v: z["task"] == j + 6
            for j, v in enumerate(["hard", "asymmetric", "payload"])
        },
    }
    for family in NAMES:
        for d in (0, 4, 8, 12):
            scopes[f"{family}_{d}"] = scopes[family] & scopes[f"d{d}"]
    for name in MODELS:
        a = z.get(name, z["raw"])
        p = probs.get(name, np.ones(N))
        assert (a[delay == 12] % 2 == 0).all()
        dy = z["y"][idx, a].astype(float) - z["y"][:, 2]
        ds = z["ok"][idx, a] - z["ok"][:, 2]
        saved = 1 - (a % 2 + a // 2).astype(float)
        value = (
            np.column_stack(
                [dy + 0.01 * saved, ds, saved, ds < 0, ds > 0, np.ones(N), a == 3]
            )
            * p[:, None]
            * 100
        )
        for scope, mask in scopes.items():
            if name not in (
                "old",
                "joint",
                "previous",
                "raw",
                "flex",
                "single",
                "suppress",
                "defer",
            ) and scope not in [
                "all",
                "d0",
                "d4",
                "d8",
                "d12",
            ]:
                continue
            seeds = z["seed"][mask]
            counts = np.bincount(seeds)
            assert counts.min() == counts.max()
            sub = value[mask]
            r = {
                "scope": scope,
                "model": name,
                "n": len(sub),
                "base": z["ok"][mask, 2].astype(float).mean() * 100,
                "cvar": 100 * tail(-dy[mask], p[mask]),
            }
            means = np.stack([np.bincount(seeds, x) / counts for x in sub.T], 1)
            for k, v in zip(metrics, means.T, strict=True):
                r[k], r[k + "_lo"], r[k + "_hi"] = ci(v)
            rows.append(r)
            for j, v in enumerate(means):
                blocks.append(
                    dict(
                        scope=scope,
                        model=name,
                        seed=9201 + j,
                        **dict(zip(metrics, v, strict=True)),
                    )
                )
    write("outcomes.csv", rows)
    write("blocks.csv", blocks)
    contrasts = []
    bykey = {(r["scope"], r["model"], r["seed"]): r for r in blocks}
    for scope in scopes:
        for model in ("joint", "single", "suppress", "raw"):
            for alt in MODELS:
                if model == alt or (scope, alt, 9201) not in bykey:
                    continue
                r = {"scope": scope, "model": model, "other": alt}
                for k in metrics:
                    v = np.array(
                        [
                            bykey[scope, model, s][k] - bykey[scope, alt, s][k]
                            for s in range(9201, 9225)
                        ]
                    )
                    r[k], r[k + "_lo"], r[k + "_hi"] = ci(v)
                contrasts.append(r)
    write("contrasts.csv", contrasts)


if __name__ == "__main__":
    report()
