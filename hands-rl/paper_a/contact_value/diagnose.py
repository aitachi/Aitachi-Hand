"""Audit predictive scores on a common skipped subset, not the threshold offsets."""

import csv
import json

import numpy as np

from analysis import byseed, ci, hold, model
from gate import METHODS, P, fit, forecast, groups, metrics, read, write
from previous import previous


def diagnose(panel, d, rows):
    cfg, w = model(20)
    v = metrics(d, cfg, w)
    p = v["pred"]
    baseline = previous(d).clip(-1, 1)
    plain = dict(cfg, cal=0, blend=False)
    a = forecast(d, plain, fit(read("fit20"), plain))
    skipped = ~v["buy"]
    for group, index in groups(d):
        m = np.broadcast_to(index[:, None, :], p.shape)
        if not m.any():
            continue
        for sub, mask in [
            ("all", m),
            ("skipped", m & skipped),
            ("bought", m & ~skipped),
        ]:
            if not mask.any():
                continue
            y = v["gain"][mask]
            for method, arr in [("a147", baseline), ("raw", a), ("calibrated", p)]:
                x = arr[mask]
                scale = byseed(mask)
                diff = byseed((v["gain"] - arr) * mask)
                if scale.min() > 0:
                    err, lo, hi = ci(diff / scale)
                else:
                    err = lo = hi = ""
                bins = np.digitize(
                    x, [-0.1, -0.05, -0.02, 0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
                )
                loss = sum(
                    abs((x[bins == b] - y[bins == b]).sum()) for b in np.unique(bins)
                ) / len(x)
                rows.append(
                    {
                        "panel": panel,
                        "group": group,
                        "subset": sub,
                        "model": method,
                        "n": len(y),
                        "prediction": x.mean(),
                        "truth": y.mean(),
                        "pooled_bias": (y - x).mean(),
                        "seed_bias": err,
                        "lo": lo,
                        "hi": hi,
                        "mse": ((x - y) ** 2).mean(),
                        "binned_error": loss,
                    }
                )


def extras():
    rows = []
    for i in [0, 1]:
        d = read(f"scale{i}")
        v = metrics(d, *model(20))
        info = json.loads(str(d["meta"]))
        assert (
            d["curve"].shape[1] == 96
            and info["steps"] == len(d["w"]) * 96 * 32 * info["width"]
        )
        assert d["kl"].max() <= 0.010001
        for k, g in enumerate(["all", *METHODS]):
            m = d["method"] >= 0 if k == 0 else d["method"] == k - 1
            rows.append(
                dict(
                    host=i,
                    group=g,
                    **info,
                    **{name: x[m].mean() for name, x in v.items()},
                )
            )
    write("scale.csv", rows)


def integrity():
    dev = read("dev0")
    for i in range(1, 21):
        cfg, w = model(i)
        assert (P / f"review{i}.md").exists()
        d = read(f"fit{i}")
        assert np.all(d["seed"] == 6100 + i)
        assert np.all(np.isfinite(w))
        with (P / f"audit{i}.csv").open() as h:
            r = next(csv.DictReader(h))
        m = metrics(dev, cfg, w)
        assert abs(m["net"].mean() - float(r["net"])) < 1e-10
        assert np.array_equal(
            m["pred"], forecast({k: dev[k] for k in ["history", "state", "w"]}, cfg, w)
        )
    print("20 archived decisions reproduced, observed inputs only")


if __name__ == "__main__":
    integrity()
    rows = []
    for key, d in [
        ("test", hold()),
        ("rail0", read("rail0")),
        ("rail1", read("rail1")),
    ]:
        diagnose(key, d, rows)
    write("calibration.csv", rows)
    extras()
