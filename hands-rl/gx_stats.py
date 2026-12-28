"""Rebuild outcomes, blocked paired intervals and subgroup counts."""

import csv

import numpy as np

from cg import read, write
from five_audit import valid
from gx import OUT, SEEDS, TEST
from gx_eval import cases

ALG = ["zero", "ppo", "sac", "td3", "trpo", "mixed"]
KEYS = [
    "ok",
    "spin",
    "steps",
    "min_pairs",
    "peak",
    "speed",
    "slip",
    "clear",
    "low_mm",
    "alternate",
    "swaps",
    "back",
    "progress",
    "upright",
    "positive_mJ",
    "other",
]


def get(name):
    return read(OUT / (name + ".json"))


def match(x, y):
    a = y.astype(int) - x.astype(int)
    rng = np.random.default_rng(190)
    n = len(a)
    blocks = a.reshape(n, 7, -1).mean(2)
    boot = blocks[
        rng.integers(n, size=(10000, n, 1)), rng.integers(7, size=(10000, 1, 7))
    ].mean((1, 2))
    return {
        "delta": float(a.mean() * 100),
        "interval": (100 * np.quantile(boot, [0.025, 0.975])).tolist(),
        "wins": int((a > 0).sum()),
        "losses": int((a < 0).sum()),
        "byseed": (100 * a.mean(1)).tolist(),
    }


def panels():
    batch = cases(range(25, 32))
    assert len({c[2] for c in batch}) == 560
    results = {}
    stats = {}
    with (OUT / "paired.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "diameter",
                "friction",
                "placement",
                "delay",
                "plan",
                "hint",
                "shape",
                "policy",
                "compensation",
                *KEYS,
            ]
        )
        for a in ALG:
            names = ["zero"] if a == "zero" else [f"{a}_{s}" for s in SEEDS]
            for name in names:
                if name != "zero":
                    log = get(name)
                    assert log["steps"] == 2048 and all(
                        40000000 <= r[3] < 49000000 for r in log["episodes"]
                    )
                    assert not {r[7] for r in log["episodes"]}.intersection(TEST[4:7])
            for m in [0, 4]:
                rows = []
                for name in names:
                    values = []
                    for d, n in [(25, 240), (28, 160), (30, 160)]:
                        data = get(f"panel_{d}_{name}_{m}")
                        assert len(data) == n
                        values.extend(data)
                    for case, row in zip(batch, values, strict=True):
                        assert valid(dict(zip(KEYS, row, strict=True))) == row[0]
                        w.writerow([*case, name, m, *row])
                    rows.append([v[0] for v in values])
                results[a, m] = np.array(rows)
    for a in ALG:
        x, y = results[a, 0], results[a, 4]
        r = stats[a] = match(x, y)
        r["n"] = int(x.size)
        r["hits"] = [int(x.sum()), int(y.sum())]
        r["counts"] = [v.sum(1).tolist() for v in (x, y)]
        r["vs_feedback"] = match(np.broadcast_to(results["zero", 4], y.shape), y)
        for field, masks in {
            "shape": [[c[-1] == s for c in batch] for s in TEST],
            "friction": [[c[1] == j for c in batch] for j in range(5)],
            "groups": [
                [c[0] % 2 == 1 for c in batch],
                [c[-1] in TEST[4:7] for c in batch],
                [c[-1] not in TEST[4:7] for c in batch],
                [c[0] % 2 == 1 and c[-1] in TEST[4:7] for c in batch],
            ],
        }.items():
            r[field] = [
                [int(x[:, mask].sum()), int(y[:, mask].sum()), len(x) * sum(mask)]
                for mask in masks
            ]
    stats["curriculum"] = {
        str(m): match(results["mixed", m], results["ppo", m]) for m in (0, 4)
    }
    return stats


def hexes():
    stats = {}
    for key, n, seed in [("order", 5, 53), ("pick", 9, 54), ("sweep", 9, 55)]:
        files = sorted(OUT.glob(key + "_*.json"))
        assert len(files) == n
        for f in files:
            rows = read(f)
            assert [r["case"] for r in rows] == [
                [
                    d,
                    j,
                    seed * 1000000 + 1000 * d + 10 * j + i,
                    20,
                    "cal",
                    "predict",
                    "hex",
                ]
                for d in range(25, 32)
                for j in range(5)
                for i in range(4)
            ]
            assert all(valid(r) == r["ok"] for r in rows)
            stats[f.stem] = {
                "lift": sum(r["lift_height_mm"] > 2 for r in rows),
                "clear": sum(r["clear"] for r in rows),
                "over60": sum(r["spin"] >= 60 for r in rows),
                "hits": sum(r["ok"] for r in rows),
                "best": max(r["spin"] for r in rows),
                "peak": sum(r["peak"] >= 6 for r in rows),
                "support": sum(r["min_pairs"] >= 2 for r in rows),
                "losses": sum(r["unsafe_events"] for r in rows),
            }
    return stats


def rig(label="loaded"):
    r = get("rig")
    rows = get(label)
    assert len(rows) == 100 and len({c[0][2] for c in rows}) == 100
    baseline = get("panel_25_zero_4") + get("panel_28_zero_4") + get("panel_30_zero_4")
    idx = cases(range(25, 32))
    get_cached = {r[0][2]: r[0][2] for r in get("loaded")}
    for c, *vals in rows:
        assert len(vals) == 4 and all(valid(v) == v["ok"] for v in vals)
        if label == "soft":
            assert c[2] == get_cached[c[2] - 6000000] + 6000000
            continue
        assert vals[0]["ok"] == baseline[idx.index(tuple(c))][0]
    return {
        "free": [float(np.mean(r[k])) for k in ("default", "fitted", "joint")],
        "loaded": [
            {
                "hits": sum(v[i]["ok"] for v in rows),
                "peak": sum(v[i]["peak"] >= 6 for v in rows),
                "clear": sum(v[i]["clear"] for v in rows),
                "support": sum(v[i]["min_pairs"] >= 2 for v in rows),
                "mean": float(np.mean([v[i]["joint_rmse"] for v in rows]))
                if i > 1
                else 0,
            }
            for i in range(1, 5)
        ],
    }


if __name__ == "__main__":
    write(
        OUT / "summary.json",
        {"main": panels(), "hex": hexes(), "rig": rig(), "soft": rig("soft")["loaded"]},
    )
