"""Paired seed intervals, schedule and risk contrasts from archived action trees."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

R = Path("runs")
NAMES = ["ppo", "a2c", "trpo", "sac", "td3"]


def write(file, rows):
    with open(file, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ci(x):
    assert x.shape == (24,) and np.isfinite(x).all()
    radius = t.ppf(0.975, 23) * x.std(ddof=1) / np.sqrt(24)
    return x.mean(), x.mean() - radius, x.mean() + radius


def analyze(panel, d, rows, seeds, comparisons):
    n = len(d["seed"])
    assert n == 368640
    idx = np.arange(n)
    masks = [
        ("all", idx >= 0),
        *[(m, d["method"] == i) for i, m in enumerate(NAMES)],
        ("contact", d["hit"]),
        ("free", ~d["hit"]),
        ("static", d["event"] == 99),
        ("early", d["event"] == 11),
        ("late", d["event"] == 18),
        *[(f"plant{i}", d["task"] == i) for i in (6, 7, 8)],
    ]
    a = d["candidate"]
    acts = {
        "candidate": a,
        "screened": d["screened"],
        "first": np.full(n, 2),
        "both": np.full(n, 3),
        "late_only": np.ones(n, int),
        "none": np.zeros(n, int),
        "no_repeat": np.minimum(a, 2),
        "no_revisit": a // 2 * 2,
    }
    for key in ["no_cvar", "no_success", "no_constraints", "no_innovation"]:
        if key in d:
            acts[key] = d[key]
    counts = np.array([0, 1, 1, 2])
    for group, mask in masks:

        def blocks(v, mask=mask):
            return (v * mask).reshape(24, -1).sum(1) / mask.reshape(24, -1).sum(1)

        changes = {}
        for label, b in acts.items():
            y = d["y"][idx, b].astype(float)
            ok = d["ok"][idx, b].astype(float)
            cost = counts[b]
            net = y - 0.01 * cost
            diff = net - (d["y"][:, 2].astype(float) - 0.01)
            effect = ok - d["ok"][:, 2]
            order = (d["y"][:, 2] - y).clip(0)[mask]
            k = int(np.ceil(0.05 * len(order)))
            row = {
                "panel": panel,
                "group": group,
                "model": label,
                "n": int(mask.sum()),
                "harm": int((effect[mask] < 0).sum()),
                "rescue": int((effect[mask] > 0).sum()),
                "tail": np.partition(order, -k)[-k:].mean(),
            }
            changes[label] = {}
            for key, v in [
                ("gain", diff),
                ("success", effect),
                ("reads", cost),
                ("score", net),
                ("rate", ok),
                ("defer", b == 1),
                ("both", b == 3),
                ("none", b == 0),
            ]:
                x = blocks(v)
                row[key], row[key + "_lo"], row[key + "_hi"] = ci(x)
                changes[label][key] = x
                if group == "all" or (
                    label in ("candidate", "screened")
                    and key in ("gain", "success", "reads")
                ):
                    seeds.extend(
                        {
                            "panel": panel,
                            "group": group,
                            "model": label,
                            "metric": key,
                            "seed": 9001 + j,
                            "value": z,
                        }
                        for j, z in enumerate(x)
                    )
            rows.append(row)
        for label, alt in changes.items():
            r = {"panel": panel, "group": group, "vs": label}
            for k in ["gain", "success", "reads"]:
                r[k], r[k + "_lo"], r[k + "_hi"] = ci(changes["candidate"][k] - alt[k])
            comparisons.append(r)


def hand():
    data = [json.loads(s) for s in (R / "transfer.jsonl").read_text().splitlines()]
    assert (
        len(data) == 324
        and len({(a["shape"], a["seed"], a["j"], a["i"], a["variant"]) for a in data})
        == 324
    )
    rows = []
    for shape in ["oval", "hex", "mild"]:
        for label in ["base", "geometry", "active"]:
            part = [a for a in data if a["shape"] == shape and a["variant"] == label]
            for a in part:
                if a["ok"]:
                    assert (
                        360 <= a["spin"] <= 370
                        and a["steps"] == 4060
                        and a["min_pairs"] >= 2
                        and a["speed"] < 0.1
                        and a["peak"] < 6
                        and min(a["swaps"]) >= 19
                        and a["clear"]
                        and a["alternate"]
                        and not a["other"]
                        and a["slip"] < 0.003
                    )
            ref = [a for a in data if a["shape"] == shape and a["variant"] == "base"]
            for x, y in zip(part, ref, strict=True):
                assert (x["seed"], x["j"], x["i"]) == (y["seed"], y["j"], y["i"])
            rows.append(
                {
                    "shape": shape,
                    "model": label,
                    "n": len(part),
                    "success": sum(a["ok"] for a in part),
                    "reach": sum(a["calls"] > 6 for a in part),
                    "second": sum(a["second"] for a in part),
                    "full": sum(a["steps"] == 4060 for a in part),
                    "support": sum(a["min_pairs"] >= 2 for a in part),
                    "force": sum(a["peak"] >= 6 for a in part),
                    "median_spin": np.median([a["spin"] for a in part]),
                    "loss": sum(
                        x["ok"] and not y["ok"] for x, y in zip(ref, part, strict=True)
                    ),
                    "recovery": sum(
                        y["ok"] and not x["ok"] for x, y in zip(ref, part, strict=True)
                    ),
                }
            )
    write("hand.csv", rows)


if __name__ == "__main__":
    rows, seeds, comparisons = [], [], []
    with np.load(R / "full.npz") as f, np.load(R / "main.npz") as f0:
        for k in f0.files:
            assert np.array_equal(f[k], f0[k])
        analyze("shock", dict(f), rows, seeds, comparisons)
    with np.load(R / "unchanged.npz") as f:
        analyze("stable_bias", dict(f), rows, seeds, comparisons)
    write("outcomes.csv", rows)
    write("paired.csv", seeds)
    write("comparisons.csv", comparisons)
    hand()
