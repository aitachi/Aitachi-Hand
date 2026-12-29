"""Locked paired inference. All comparisons use plant and seed matched arms."""

import hashlib
import json

import numpy as np
from scipy.stats import t

from gate import METHODS, P, fit, forecast, groups, inputs, metrics, read, write


def model(i):
    return json.loads((P / f"config{i}.json").read_text()), np.load(P / f"gate{i}.npy")


def hold():
    with open("lock.json") as file:
        lock = json.load(file)
    assert (
        lock["winner"] == 20
        and hashlib.sha256((P / "gate20.npy").read_bytes()).hexdigest() == lock["hash"]
    )
    parts = []
    for i in range(1, 25):
        d = read(f"hold{i}")
        assert (d["seed"] == 6400 + i).all() and np.array_equal(
            d["task"], np.tile([6, 7, 8], 5)
        )
        assert np.array_equal(d["method"], np.arange(5).repeat(3))
        assert (
            d["kl"].max() <= 0.010001 and json.loads(str(d["meta"]))["width"] == 12288
        )
        parts.append(d)
    return {
        k: np.concatenate([a[k] for a in parts])
        for k in parts[0]
        if k not in ("smi", "meta")
    }


def ci(x):
    assert len(x) == 24 and np.isfinite(x).all()
    avg = float(x.mean())
    half = t.ppf(0.975, 23) * x.std(ddof=1) / np.sqrt(24)
    return avg, avg - half, avg + half


def byseed(v):
    return v.reshape(24, -1).mean(1)


def evaluate(name, d, summary, seeds, prices, omit):
    cfg, w = model(20)
    a = metrics(d, cfg, w)
    a["raw"] = a["net"] + 0.01 * a["buy"]
    # Fitted on the same contexts without the ordinal calibration.
    plain = dict(cfg, cal=0, blend=False)
    fitdata = read("fit20")
    ridge = fit(fitdata, plain)
    a["before"] = forecast(d, plain, ridge)
    assert np.allclose(w[: len(ridge)], ridge)
    a["squared_before"] = (a["before"] - a["gain"]) ** 2
    assert np.allclose(a["pred"], forecast(inputs(d), cfg, w))
    assert np.array_equal(d["y"][:, 4, :, 0], d["y"][:, 4, :, 1])
    assert np.array_equal(d["y"][:, 0, :, 2], d["y"][:, 0, :, 1])
    assert np.allclose(a["diff"], (~a["buy"]) * (0.01 - a["gain"]))
    for k in (
        "net",
        "expiry",
        "blind",
        "random",
        "never",
        "success",
        "success_all",
        "buy",
        "timing",
        "diff",
    ):
        for i, v in enumerate(byseed(a[k])):
            seeds.append({"panel": name, "metric": k, "seed": 6401 + i, "value": v})
    masks = [(g, np.broadcast_to(m[:, None, :], a["net"].shape)) for g, m in groups(d)]
    masks.extend(
        (
            f"age{j * 4}",
            np.broadcast_to(np.arange(4)[None, :, None] == j, a["net"].shape),
        )
        for j in range(4)
    )
    if name == "test":
        for m in range(5):
            for j in [6, 7, 8]:
                masks.append(
                    (
                        METHODS[m] + str(j),
                        np.broadcast_to(
                            ((d["task"] == j) & (d["method"] == m))[:, None, None],
                            a["net"].shape,
                        ),
                    )
                )
    for g, mask in masks:
        if not mask.any():
            continue
        skip = mask & ~a["buy"]
        ns = byseed(mask)
        assert ns.min() > 0

        def agg(x, mask=mask, ns=ns):
            return byseed(mask * x) / ns

        row = {
            "panel": name,
            "group": g,
            "count": int(mask.sum()),
            "skip": int(skip.sum()),
        }
        for k, v in a.items():
            row[k] = agg(v).mean()
        for k in ["gain", "pred", "before"]:
            row["skipped_" + k] = float(a[k][skip].mean()) if skip.any() else ""
        for k in ["expiry", "random", "never", "blind"]:
            row["d_" + k], row["lo_" + k], row["hi_" + k] = ci(agg(a["net"] - a[k]))
        row["d_success"], row["lo_success"], row["hi_success"] = ci(
            agg(a["success"].astype(float) - a["success_all"])
        )
        row["vol"] = row["d_expiry"] - row["d_random"]
        summary.append(row)
    for price in [0.002, 0.005, 0.01, 0.02, 0.04, 0.08]:
        v = metrics(d, cfg, w, price)
        difference, lo, hi = ci(byseed(v["diff"]))
        prices.append(
            {
                "panel": name,
                "cost": price,
                "net": v["net"].mean(),
                "expiry": v["expiry"].mean(),
                "buy": v["buy"].mean(),
                "difference": difference,
                "lo": lo,
                "hi": hi,
                "vs_never": (v["net"] - v["never"]).mean(),
            }
        )
    variants = {
        "no_cal": plain,
        "no_load": dict(cfg, load=0, orient=0),
        "no_response": dict(cfg, physical=0),
        "no_strength": dict(cfg, strength=0),
        "no_direction": dict(cfg, orient=0),
        "no_decay": dict(cfg, saturate=0),
        "no_risk": dict(
            cfg, cross=0, risk=0, physical=0, strength=0, saturate=0, orient=0
        ),
        "simple": model(1)[0],
        "threshold": model(13)[0],
        "eight_bins": model(19)[0],
    }
    for key, option in variants.items():
        z = metrics(d, option, fit(fitdata, option))
        delta, lo, hi = ci(byseed(a["net"] - z["net"]))
        omit.append(
            {
                "panel": name,
                "removed_or_design": key,
                "full_minus_alt": delta,
                "lo": lo,
                "hi": hi,
                "buy": z["buy"].mean(),
                "diff": z["diff"].mean(),
                "mse": z["mse"].mean(),
            }
        )


def bench():
    rows = []
    for fn in [
        "dev0",
        *[f"fit{i}" for i in range(1, 21)],
        *[f"hold{i}" for i in range(1, 25)],
    ]:
        d = read(fn)
        meta = json.loads(str(d["meta"]))
        assert np.isclose(meta["avg"], d["smi"][:, 0].mean())
        assert np.all(np.isfinite(d["w"])) and d["kl"].max() <= 0.010001
        rows.append(
            dict(
                run=fn,
                **meta,
                samples=len(d["smi"]),
                kl_max=float(d["kl"].max()),
                rate=meta["steps"] / meta["seconds"],
            )
        )
    write("gpu.csv", rows)


if __name__ == "__main__":
    import sys

    rows = []
    seeds = []
    prices = []
    omit = []
    bench()
    d = hold()
    evaluate("test", d, rows, seeds, prices, omit)
    if "external" in sys.argv:
        for i in range(2):
            evaluate(f"rail{i}", read(f"rail{i}"), rows, seeds, prices, omit)

        def vector(name):
            return np.array(
                [
                    r["value"]
                    for r in seeds
                    if r["panel"] == name and r["metric"] == "diff"
                ]
            )

        delta, lo, hi = ci(vector("rail1") - vector("rail0"))
        write("contact_effect.csv", [{"delta": delta, "lo": lo, "hi": hi}])
    for k, v in [
        ("outcomes", rows),
        ("paired", seeds),
        ("costs", prices),
        ("ablation", omit),
    ]:
        write(k + ".csv", v)
    for r in rows:
        if r["panel"] == "test" or r["group"] == "all":
            print(
                r["panel"],
                r["group"],
                *[
                    round(float(r[k] or 0) * 100, 4)
                    for k in (
                        "buy",
                        "d_expiry",
                        "lo_expiry",
                        "hi_expiry",
                        "d_random",
                        "skipped_pred",
                        "skipped_gain",
                    )
                ],
            )
