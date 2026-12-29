"""Locked external outcomes, paired comparisons, coverage and conservative diagnostics."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from decision import METHODS, OLD, R, decide, fit, labels, read, write


def locked():
    info = json.loads(Path("lock.json").read_text())
    for name, digest in info["checks"].items():
        assert (
            hashlib.sha256(
                Path(name).read_bytes()
                if name.endswith(".npy")
                else Path(name).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            == digest
        ), name
    i = info["winner"]
    return (
        i,
        json.loads((R / f"config{i}.json").read_text()),
        np.load(R / f"table{i}.npy"),
    )


def ci(v):
    assert len(v) == 24
    mean = v.mean()
    half = t.ppf(0.975, 23) * v.std(ddof=1) / np.sqrt(24)
    return (mean, mean - half, mean + half)


def transfer():
    ds = [read(R / f"hold{i}.npz") for i in range(1, 25)]
    for i, a in enumerate(ds):
        assert (a["seed"] == 8401 + i).all() and (
            a["task"] == np.tile([6, 7, 8], 5)
        ).all()
        assert (a["method"] == np.repeat(np.arange(5), 3)).all()
        assert np.array_equal(a["y"][:, 4, :, 0], a["y"][:, 4, :, 1])
        assert np.max(a["kl"]) <= 0.010001
    write(
        "test_gpu.csv",
        [dict(seed=i + 8401, **json.loads(str(a["meta"]))) for i, a in enumerate(ds)],
    )
    return {
        k: np.concatenate([a[k] for a in ds])
        for k in [
            "seed",
            "method",
            "task",
            "w",
            "state",
            "history",
            "hit",
            "when",
            "ok",
            "y",
        ]
    }


def masks(d):
    yield "all", d["method"] >= 0
    for i, m in enumerate(METHODS):
        yield m, d["method"] == i
    if "task" in d:
        for i in [6, 7, 8]:
            yield f"plant{i}", d["task"] == i
    yield "contact", d["hit"]
    yield "free", ~d["hit"]
    for i in [99, 11, 18]:
        yield f"event{i}", d["when"] == i


def evaluate(d, panel, rows, paired, ablation):
    from gate import forecast

    i, c, table = locked()
    g, b = labels(d)
    obs = {k: d[k] for k in ["state", "w", "history", "method"]}
    skip, pred, u, _l = decide(obs, c, table)
    old = forecast(
        d, json.loads((OLD / "config20.json").read_text()), np.load(OLD / "gate20.npy")
    )
    full = d["y"][:, :4, :, 1].astype(float) - 0.01
    success = d["ok"][:, :4, :, 1].astype(float)
    vals = {
        "skip": skip,
        "net": skip * (0.01 - g),
        "success": -skip.astype(float) * b,
        "vs_old": (skip.astype(float) - (old <= 0.01)) * (0.01 - g),
        "vs_equal": (skip - skip.mean(-1, keepdims=True)) * (0.01 - g),
        "all_net": full,
        "all_success": success,
    }
    for name, m in masks(d):
        if m.ndim == 1:
            m = m[:, None]
        mask = np.broadcast_to(m[:, None, :], g.shape)
        n = mask.reshape(24, -1).sum(1)
        if not n.min():
            continue
        a = skip & mask
        r = {
            "panel": panel,
            "group": name,
            "n": int(n.sum()),
            "skips": int(a.sum()),
            "harm": int((a & (b > 0)).sum()),
            "rescue": int((a & (b < 0)).sum()),
        }
        for k, v in vals.items():
            seed = (v * mask).reshape(24, -1).sum(1) / n
            r[k], r[k + "_lo"], r[k + "_hi"] = ci(seed)
            if k == "success":
                r["loss_seeds"] = int((seed < 0).sum())
            if name == "all" or k in ("net", "success"):
                paired.extend(
                    {
                        "panel": panel,
                        "group": name,
                        "metric": k,
                        "seed": 8401 + j,
                        "value": x,
                    }
                    for j, x in enumerate(seed)
                )
        for k, v in [
            ("gain", g),
            ("pred", pred),
            ("old", old),
            ("upper", u),
            ("excess", g - u),
        ]:
            r[k] = v[a].mean() if a.any() else ""
        rows.append(r)
        if name in ["all", *METHODS, "contact", "event18"]:
            print(
                panel,
                name,
                *[
                    round(r[k] * 100, 4)
                    for k in [
                        "skip",
                        "net",
                        "net_lo",
                        "net_hi",
                        "success",
                        "success_lo",
                        "success_hi",
                    ]
                ],
                r["harm"],
                r["rescue"],
            )

    source = read(R / f"fit{i}.npz")
    for tag, options in [
        ("mean", {"z": 0, "s": 0}),
        ("no_sharing", {"share": -10}),
        ("point_energy", {"gauss": 0}),
        ("single_mass", {}),
        ("no_cluster", {"cluster": 0}),
        ("no_success", {}),
        ("risk_only", {"proxy": []}),
    ]:
        cfg = dict(c, **options)
        if tag == "single_mass":
            cfg.pop("spread", None)
        t0 = fit(source, cfg)
        if tag == "no_success":
            t0[:, 4:6] = 0
        if tag == "mean":
            t0[~np.isfinite(t0)] = 0
        alt = decide(obs, cfg, t0)[0]
        diff = skip.astype(float) - alt
        r = {
            "panel": panel,
            "alt": tag,
            "skip": alt.mean(),
            "net": (alt * (0.01 - g)).mean(),
            "success": -(alt * b).mean(),
        }
        for k, v in [("net", diff * (0.01 - g)), ("success", -diff * b)]:
            r["d_" + k], r[k + "_lo"], r[k + "_hi"] = ci(v.reshape(24, -1).mean(-1))
        ablation.append(r)


if __name__ == "__main__":
    rows, paired, ablation = [], [], []
    evaluate(transfer(), "servo", rows, paired, ablation)
    evaluate(read(R / "arm.npz"), "arm", rows, paired, ablation)
    write("outcomes.csv", rows)
    write("paired.csv", paired)
    write("ablation.csv", ablation)
