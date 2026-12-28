"""Independent outcome reconstruction, exact matched tests and grouped uncertainty."""

import csv
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

from cg import read, write
from rx_eval import cases

OUT = Path(__file__).resolve().parent / "five"


def get(tag):
    return read(OUT / f"{tag}.json")


def valid(v):
    return (
        v["steps"] == 4060
        and v["clear"]
        and not v["other"]
        and v["low_mm"] > 2
        and v["upright"] > 0.97
        and 360 <= v["spin"] <= 370
        and v["speed"] < 0.1
        and v["slip"] < 0.003
        and min(v["swaps"]) >= 19
        and v["alternate"]
        and v["back"] < 1
        and v["progress"] > 0
        and min(v["positive_mJ"]) > 0.05
        and v["peak"] < 6
        and v["min_pairs"] >= 2
    )


def verify(data, start):
    assert [tuple(r["case"]) for r in data] == cases(range(25, 32), start)
    assert len(data) == 350 and all(valid(r) == r["ok"] for r in data)


def compare(x, y):
    a = np.array([r["ok"] for r in x], int)
    b = np.array([r["ok"] for r in y], int)
    g = int((b > a).sum())
    l = int((b < a).sum())
    p = min(1.0, 2 * sum(comb(g + l, i) for i in range(min(g, l) + 1)) / 2 ** (g + l))
    z = (b - a).reshape(-1, 7, 5, 5, 2)
    d = z.mean((0, 2, 3, 4))
    rng = np.random.default_rng(507)
    boot = d[rng.integers(7, size=(30000, 7))].mean(1) * 100
    sign = np.array(list(product([-1, 1], repeat=7))) @ d
    return {
        "base": int(a.sum()),
        "hits": int(b.sum()),
        "n": len(x),
        "gain": g,
        "loss": l,
        "pp": round(float(100 * (b - a).mean()), 3),
        "p": p,
        "interval": np.round(np.percentile(boot, [2.5, 97.5]), 3).tolist(),
        "cluster_p": float(np.mean(abs(sign) >= abs(d.sum()) - 1e-10)),
        "panel": b.reshape(-1, 350).sum(1).tolist(),
        "shape": b.reshape(z.shape).sum((0, 1, 2, 4)).tolist(),
        "friction": b.reshape(z.shape).sum((0, 1, 3, 4)).tolist(),
        "diameter": b.reshape(z.shape).sum((0, 2, 3, 4)).tolist(),
        "missed_pair": sum(r["min_pairs"] < 2 for r in y),
        "early": sum(r["steps"] < 4060 for r in y),
        "angle_only": sum(r["steps"] == 4060 and abs(r["spin"] - 365) > 5 for r in y),
        "overforce": sum(r["peak"] >= 6 for r in y),
        "unstable": sum(
            r["steps"] == 4060 and (r["slip"] >= 0.003 or r["speed"] >= 0.1) for r in y
        ),
    }


def audit():
    arms = {k: [] for k in ["0", "1", "2", "3", "4", "1234", "B", "5"]}
    dev = get("development")
    assert len(dev["data"]) == 60
    train_seeds = {v["src"]["case"][2] for v in dev["data"]}
    for start, key in [(32000000, "bullet"), (33000000, "retest")]:
        for k in ["0", "1", "2", "3", "4", "1234"]:
            rows = get(f"{start}_{k}")
            verify(rows, start)
            arms[k] += rows
        data = get(key)
        src = [v["src"] for v in data]
        verify(src, start)
        assert not train_seeds.intersection(v["case"][2] for v in src)
        assert all(
            r["ok"] == s["ok"] and abs(r["spin"] - s["spin"]) < 1e-7
            for r, s in zip(arms["0"][-350:], src)
        )
        for r in data:
            v = r["results"]
            assert all(valid(t) == t["ok"] for t in v.values())
            arms["B"].append(v["0"])
            arms["5"].append(v[str(dev["choices"][r["src"]["case"][1]])])
    summary = {
        k: compare(arms["B" if k in ["B", "5"] else "0"], v) for k, v in arms.items()
    }
    for k in ["B", "5"]:
        summary[k]["both"] = sum(
            x["ok"] and y["ok"] for x, y in zip(arms["0"], arms[k])
        )
    running = 0.0
    for i, k in enumerate(sorted("12345", key=lambda k: summary[k]["p"])):
        running = max(running, min(1.0, (5 - i) * summary[k]["p"]))
        summary[k]["holm"] = running
    for k in ["0", "stroke", "lift", "4", "0_ppo", "4_ppo"]:
        rows = get("35000000_" + k)
        verify(rows, 35000000)
        summary["fresh_" + k] = compare(
            get("35000000_" + ("0_ppo" if "ppo" in k else "0")), rows
        )
    for key in ("J", "J5"):
        arms[key] = []
    for start in (32000000, 33000000):
        joint = get(f"joint_{start}")
        verify([r["src"] for r in joint], start)
        for r, t in zip(joint, get(f"{start}_4"), strict=True):
            assert (
                t["ok"] == r["src"]["ok"] and abs(t["spin"] - r["src"]["spin"]) < 1e-7
            )
            v = r["results"]
            assert all(valid(z) == z["ok"] for z in v.values())
            arms["J"].append(v["0"])
            arms["J5"].append(v[str(dev["choices"][t["case"][1]])])
    for k, baseline in [("J", "B"), ("J5", "5")]:
        summary[k] = compare(arms[baseline], arms[k])
        summary[k]["both"] = sum(
            x["ok"] and y["ok"] for x, y in zip(arms["4"], arms[k])
        )
    with (OUT / "paired.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["diameter", "friction_id", "seed", "shape", *arms])
        for i, r in enumerate(arms["0"]):
            w.writerow(
                [
                    *r["case"][:3],
                    r["case"][-1],
                    *[int(rows[i]["ok"]) for rows in arms.values()],
                ]
            )
    write(OUT / "summary.json", summary)
    return summary


if __name__ == "__main__":
    for k, r in audit().items():
        print(
            k,
            r["hits"],
            r["gain"],
            r["loss"],
            r["interval"],
            r.get("holm", ""),
            r["shape"],
            r["friction"],
        )
