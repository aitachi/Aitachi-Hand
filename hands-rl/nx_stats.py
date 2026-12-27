"""Paired, crossed bootstrap for the extension. Keep scenes aligned."""

import numpy as np

from cg import read, write
from nx_control import OUT

SEEDS = [11, 22, 33, 44, 55]


def rows(tag):
    return read(OUT / f"{tag}.json")


def compare(names, base):
    b = rows(base)
    data = [rows(n) for n in names]
    keys = [r["case"][:3] for r in b]
    assert len(set(map(tuple, keys))) == len(keys)
    assert all([r["case"][:3] for r in a] == keys for a in data)
    ds = sorted({k[0] for k in keys})
    y = np.array([[r["ok"] for r in a] for a in data], float)
    x = np.array([r["ok"] for r in b], float)

    def interval(diff):
        z = diff.reshape(len(names), len(ds), -1)
        rng = np.random.default_rng(846)
        # Cluster by diameter and policy independently. Five friction strata held fixed.
        boot = []
        for _ in range(20):
            s = rng.integers(len(names), size=(1000, len(names)))
            d = rng.integers(len(ds), size=(1000, len(ds)))
            boot.extend(z.mean(2)[s[:, :, None], d[:, None, :]].mean((1, 2)))
        return np.round(np.percentile(boot, [2.5, 97.5]) * 100, 3).tolist()

    return {
        "arms": names,
        "control": base,
        "n": len(b),
        "wins": int((y > x).sum()),
        "losses": int((y < x).sum()),
        "passed": int(y.sum()),
        "den": y.size,
        "control_passed": int(x.sum()),
        "delta": round(float((y - x).mean() * 100), 3),
        "ci": interval(y - x),
        "rate_ci": interval(y),
        "by_d": np.round(
            y.reshape(len(names), len(ds), -1).mean((0, 2)) * 100, 2
        ).tolist(),
    }


def summary():
    counts = {}
    for f in sorted(OUT.glob("*.json")):
        a = read(f)
        if (
            isinstance(a, list)
            and isinstance(a[0], dict)
            and "ok" in a[0]
            and f.stem != "bullet"
        ):
            counts[f.stem] = [sum(r["ok"] for r in a), len(a)]
    paired = {
        k: compare([f"{k}_{s}" for s in SEEDS], base)
        for k, base in zip(
            ["ppo", "zero", "final", "unseen", "pool", "lock"],
            ["base_fb", "zero_0", "final_fb", "unseen_0", "pool_0", "lock_0"],
        )
    }
    for tag in ("legacy", "repeat"):
        paired[tag] = compare([f"{tag}_{s}" for s in SEEDS], tag + "_0")
    for a, b in [
        ("final_match", "final_old"),
        ("final_predict", "final_lag"),
        ("final_fb", "final_grid"),
        ("final_fb", "final_match"),
        ("lock_0", "lock_fb"),
        ("lock_11", "lock_pi"),
        ("material_11", "material_0"),
    ]:
        paired[a + "-" + b] = compare([a], b)
    write(
        OUT / "results.json",
        {
            "total": sum(n for _, n in counts.values()),
            "counts": counts,
            "paired": paired,
        },
    )
    for k, v in paired.items():
        print(k, v["passed"], v["control_passed"], v["delta"], v["ci"])


if __name__ == "__main__":
    summary()
