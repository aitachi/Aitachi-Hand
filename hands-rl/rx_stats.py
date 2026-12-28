"""Study III paired endpoints. Repeated seeds are not independent scenes."""

import numpy as np

from cg import read, write
from rx_control import OUT, SHAPES
from rx_eval import cases


def load(tag):
    return read(OUT / f"{tag}.json")


def mask(tag, sub=None):
    a = load(tag)
    assert [tuple(v["case"]) for v in a] == cases(range(25, 32))
    return np.array([(r[sub] if sub else r)["ok"] for r in a], dtype=int)


def stats(a):
    a = np.atleast_2d(a).reshape(-1, 7, 5, 5, 2)
    return {
        "n": int(a.size),
        "hits": int(a.sum()),
        "rate": round(float(a.mean() * 100), 3),
        "shape": a.sum((0, 1, 2, 4)).tolist(),
        "friction": a.sum((0, 1, 3, 4)).tolist(),
        "by_shape_mu": a.sum((0, 1, 4)).tolist(),
    }


def delta(y, x):
    diff = np.atleast_2d(y - x)
    z = diff.reshape(len(diff), 7, -1).mean(2)
    rng = np.random.default_rng(8557)
    s = rng.integers(len(diff), size=(20000, len(diff), 1))
    d = rng.integers(7, size=(20000, 1, 7))
    ci = np.percentile(z[s, d].mean((1, 2)) * 100, [2.5, 97.5])
    return {
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "pp": round(float(diff.mean() * 100), 3),
        "ci": np.round(ci, 3).tolist(),
    }


def summarize():
    a = {
        mode: mask(f"main_{mode}_0") for mode in ("blind", "static", "passive", "full")
    }
    for name, prefix in [("ppo", "main_full_"), ("long", "long_full_-")]:
        a[name] = np.array([mask(prefix + str(s)) for s in [11, 22, 33]])
    c = {k: delta(a["full"], a[k]) for k in ["blind", "static", "passive"]}
    for k in ["ppo", "long"]:
        c[k] = delta(a[k], a["full"])
    c["budget"] = delta(a["long"], a["ppo"])
    for k, mu in [("fb", a["full"]), ("ppo", a["ppo"][0])]:
        for panel in ("cross", "track"):
            tag = panel + "_" + k
            np.testing.assert_array_equal(mask(tag), mu)
            a[tag] = mask(tag, "bullet")
            a["both_" + tag] = a[tag] * mu
        c["tempo_" + k] = delta(a["track_" + k], a["cross_" + k])
    for panel in ("cross", "track"):
        c[panel] = delta(a[panel + "_ppo"], a[panel + "_fb"])
    for i in (22, 33):
        np.testing.assert_array_equal(mask(f"cross_{i}"), mask(f"main_full_{i}"))
    for panel, sub in [("cross", "bullet"), ("track", "tracking")]:
        y = np.stack([a[panel + "_ppo"], mask("cross_22", sub), mask("cross_33", sub)])
        a[panel + "_all"] = y
        a["both_" + panel + "_all"] = y * a["ppo"]
        c[panel + "_all"] = delta(y, a[panel + "_fb"])
    c["tempo_all"] = delta(a["track_all"], a["cross_all"])
    delays = [0, 20, 60, 100]
    expected = [
        (*case[:3], lag, *case[4:])
        for case in cases(range(25, 32), 25500000)[::2]
        for lag in delays
    ]
    delay_counts = {}
    for seed in (0, 11):
        data = load(f"delay_full_{seed}")
        assert [tuple(r["case"]) for r in data] == expected
        delay_counts[str(seed)] = [
            sum(r["ok"] for r in data if r["case"][3] == lag) for lag in delays
        ]
    out = {
        "delay_ms": delays,
        "delay_passes_per_175": delay_counts,
        "shapes": SHAPES,
        "scores": {k: stats(v) for k, v in a.items()},
        "contrasts": c,
    }
    write(OUT / "summary.json", out)
    return out


if __name__ == "__main__":
    data = summarize()
    for k, v in data["scores"].items():
        print(k, v["hits"], v["n"], v["shape"], v["friction"])
    for k, v in data["contrasts"].items():
        print(k, v["pp"], v["ci"])
