"""Analyze locked interventions and paired in-sample ablations. Never chooses a model."""

import csv
import json

import numpy as np

from study import C, P, assess, fit, predict, read, stats, write


def frozen(i):
    return json.loads((P / f"cfg{i}.json").read_text()), np.load(P / f"w{i}.npy")


def merge():
    parts = [read("validation" + str(i)) for i in range(3)]
    d = {}
    for k in parts[0]:
        if k in ["torch", "gpu"]:
            continue
        a = np.concatenate([v[k] for v in parts], axis=1)
        d[k] = a[:, np.argsort(np.concatenate([v["seed"][0] for v in parts]))].reshape(
            -1, *a.shape[2:]
        )
        assert np.isfinite(d[k]).all()
    assert np.array_equal(d["seed"], np.tile(np.arange(5101, 5125), 7))
    assert np.array_equal(d["task"], np.arange(7).repeat(24))
    return d


def report(d, tag, name, rows, seeds, costs, ablations):
    cfg, w = frozen(20)
    v = assess(d, tag, cfg, w)
    y = d[tag + "y"]
    assert np.array_equal(y[:, 4, :, 0], y[:, 4, :, 1]) and not v["buy"][:, 4].any()
    v["expiry"] = v["always"].copy()
    v["expiry"][:, 4] = v["never"][:, 4]
    v["raw"] = v["net"] + C * v["buy"]
    groups = [("all", slice(None), slice(None)), ("usable", slice(None), slice(4))]
    groups.extend((f"delay{4 * i}", slice(None), i) for i in range(5))
    groups.extend(
        (f"task{i}", d["task"] == i, slice(None)) for i in np.unique(d["task"])
    )

    def avg(a):
        return (
            a.reshape(-1, 24).mean(0)
            if a.ndim == 1
            else a.reshape(len(a) // 24, 24, -1).mean((0, 2))
        )

    for g, m, j in groups:
        values = {k: avg(x[m, j]) for k, x in v.items()}
        row = dict(panel=name, group=g, **{k: x.mean() for k, x in values.items()})
        for k in ["always", "never", "matched", "expiry", "blind", "zero"]:
            row["d_" + k], row["lo_" + k], row["hi_" + k] = stats(
                values["net"] - values[k]
            )
        rows.append(row)
        if g == "all":
            for i in range(24):
                seeds.append(
                    dict(
                        panel=name,
                        seed=5101 + i,
                        **{k: x[i] for k, x in values.items()},
                    )
                )
    p = predict(d, tag, cfg, w)
    for price in [0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08]:
        q = (p > price).astype(float)
        ret = v["never"] + q * (y[..., 1] - v["never"] - price)
        simple = np.where(
            np.arange(5)[None, :, None] < 4, y[..., 1] - price, v["never"]
        )
        delta, lo, hi = stats(avg(ret - simple))
        costs.append(
            {
                "panel": name,
                "cost": price,
                "net": ret.mean(),
                "buy": q.mean(),
                "expiry": simple.mean(),
                "never": v["never"].mean(),
                "delta": delta,
                "lo": lo,
                "hi": hi,
            }
        )
    if tag:
        return
    for variant, (c, b) in variants.items():
        a = assess(d, tag, c, b)
        delta, lo, hi = stats(avg(v["net"] - a["net"]))
        ablations.append(
            {
                "panel": name,
                "variant": variant,
                "net": a["net"].mean(),
                "buy": a["buy"].mean(),
                "full_minus_variant": delta,
                "lo": lo,
                "hi": hi,
            }
        )


def checks():
    records = []
    for i in range(1, 21):
        a = read(f"fit{i}")
        assert a["iteration"] == i
        cfg, w = frozen(i)
        assert np.allclose(fit(a, cfg), w, rtol=1e-8, atol=1e-10)
        with (P / f"score{i}.csv").open() as h:
            row = next(csv.DictReader(h))
        assert (P / f"review{i}.md").exists()
        records.append(dict(iteration=i, **row))
    assert max(records, key=lambda r: float(r["net"]))["iteration"] == 20
    write("trajectory.csv", records)
    a, b = read("dev"), read("telemetry")
    for k in [
        "w",
        "curve",
        "task",
        "x",
        "y",
        "success",
        "shiftx",
        "shifty",
        "shiftsuccess",
    ]:
        assert np.array_equal(a[k], b[k][..., :5] if k.endswith("x") else b[k])
    cfg, w = frozen(20)
    assert np.array_equal(
        predict(b, "", cfg, w), predict({"x": b["x"], "w": b["w"]}, "", cfg, w)
    )


if __name__ == "__main__":
    checks()
    variants = {}
    cal = read("fit20")
    for i in [1, 3, 5, 6, 7, 10, 11, 12, 14, 15, 19]:
        cfg, _ = frozen(i)
        variants[f"design{i}"] = cfg, fit(cal, cfg)
    for key in ["cross", "gain", "quad", "boundary", "honest", "prop"]:
        cfg, _ = frozen(20)
        cfg[key] = 0
        variants["omit_" + key] = cfg, fit(cal, cfg)
    raw = merge()
    rows = []
    seeds = []
    costs = []
    ablations = []
    for name, mask in [("source", raw["task"] < 4), ("target", raw["task"] >= 4)]:
        d = {k: v[mask] for k, v in raw.items()}
        for tag in ["", "shift"]:
            report(d, tag, name + tag, rows, seeds, costs, ablations)
    for fn, data in [
        ("summary", rows),
        ("seeds", seeds),
        ("prices", costs),
        ("ablation", ablations),
    ]:
        write(fn + ".csv", data)
    for r in rows:
        if r["group"] in ("all", "usable") or r["panel"] == "target":
            print(
                r["panel"],
                r["group"],
                *[
                    round(r[k] * 100, 4)
                    for k in [
                        "net",
                        "buy",
                        "success",
                        "d_always",
                        "d_never",
                        "d_matched",
                        "d_expiry",
                        "lo_expiry",
                        "hi_expiry",
                        "d_blind",
                    ]
                ],
            )
