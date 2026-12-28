"""Reconstruct strict endpoints and check matched identifiers before computing rates."""

import csv
import functools
import operator

import numpy as np

from cg import read, write
from five_audit import valid
from gx import TEST
from hx_panel import ALG, NAMES, OUT, SEEDS, panel


def get(name):
    return read(OUT / (name + ".json"))


def summarize(rows):
    assert rows and all(r["ok"] == valid(r) for r in rows)
    return {
        "n": len(rows),
        "pass": sum(r["ok"] for r in rows),
        "peak": sum(r["peak"] >= 6 for r in rows),
        "pairs": sum(r["min_pairs"] >= 2 for r in rows),
        "clear": sum(r["clear"] for r in rows),
        "lift": sum(r["lift_height_mm"] > 2 for r in rows),
        "median": float(np.median([r["spin"] for r in rows])),
        "max": max(r["spin"] for r in rows),
        "angle": sum(360 <= r["spin"] <= 370 for r in rows),
    }


def grouped(rows):
    return {
        "total": summarize(rows),
        "shape": {a: summarize([r for r in rows if r["case"][-1] == a]) for a in TEST},
        "friction": [
            summarize([r for r in rows if r["case"][1] == j]) for j in range(5)
        ],
    }


def audit():
    scenes = panel()
    assert len(set(scenes)) == 560
    data = {}
    episodes = 0
    for name in NAMES:
        rows = get("test_" + name)
        assert [tuple(r["case"]) for r in rows] == scenes
        if name not in ("base", "zero"):
            info = get(name)
            assert (
                info["steps"] == 8192
                and info["algorithm"] + "_" + str(info["seed"]) == name
            )
            assert all(40000000 <= r[3] < 49000000 for r in info["episodes"])
            episodes += len(info["episodes"])
        data[name] = rows
    result = {"episodes": episodes}
    for a in ["base", "zero", *ALG]:
        groups = [data[a]] if a in data else [data[f"{a}_{s}"] for s in SEEDS]
        rows = functools.reduce(operator.iadd, groups, [])
        v = result[a] = grouped(rows)
        v["seeds"] = [sum(t["ok"] for t in q) for q in groups]
        delta = np.array(
            [
                int(x["ok"]) - int(y["ok"])
                for x, y in zip(rows, data["zero"] * len(groups), strict=True)
            ]
        )
        v.update(gain=int((delta > 0).sum()), loss=int((delta < 0).sum()))
        if a in ALG:
            gpu = get("gpu_" + a)
            assert gpu["agree"] and abs(gpu["pp"] - 100 * delta.mean()) < 1e-9
            v.update(gpu)
    for label in ["closed", "closed_force", "torque", "limit"]:
        raw = get(label)
        assert (
            len({tuple(v[0]) for v in raw})
            == len(raw)
            == (36 if label in ["torque", "limit"] else 100)
        )
        assert all(r["case"] == v[0] for v in raw for r in v[1:])
        result[label] = [
            summarize(list(col)) for col in list(zip(*raw, strict=True))[1:]
        ]
    assert [r[0] for r in get("closed")] == [r[0] for r in get("closed_force")]
    for label in ["search", "arc", "brake"]:
        v = get(label)
        assert all(r["ok"] == valid(r) for r in v)
        result[label] = {
            "n": len(v),
            "hits": sum(r["ok"] for r in v),
            "best": max(v, key=lambda r: r["spin"]),
        }
    for label in ["grid", "force"]:
        u, c, r = get(label)
        assert len(u) * len(c) == len(r)
        result[label] = {
            "n": len(r),
            "hits": sum(v[5] for v in r),
            "best": max(r, key=lambda v: v[0]),
        }
    for label, n in [("interlock", 210), ("stride", 210), ("confirm", 420)]:
        rows = get(label)
        assert len(rows) == len({tuple(q[0]["case"]) for q in rows}) == n
        assert all(all(v["case"] == q[0]["case"] for v in q) for q in rows)
        result[label] = [
            {
                "total": summarize(v),
                **{
                    shape: summarize([x for x in v if x["case"][-1] == shape])
                    for shape in TEST[-3:]
                },
            }
            for v in zip(*rows, strict=True)
        ]
    with (OUT / "outcomes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        fields = [
            "ok",
            "spin",
            "steps",
            "clear",
            "peak",
            "min_pairs",
            "swaps",
            "alternate",
            "positive_mJ",
            "speed",
            "slip",
            "upright",
            "other",
            "back",
            "low_mm",
            "progress",
            "lift_height_mm",
        ]
        w.writerow(
            [
                "policy",
                "diameter",
                "friction",
                "seed",
                "lag",
                "plan",
                "hint",
                "shape",
                *fields,
            ]
        )
        for name, rows in data.items():
            for v in rows:
                w.writerow([name, *v["case"], *[v[k] for k in fields]])
    return result


if __name__ == "__main__":
    write(OUT / "summary.json", audit())
