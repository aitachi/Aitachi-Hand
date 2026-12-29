"""Refit ORCA event strata, holding entire policy seeds apart."""

import json

import numpy as np

from decision import R, write
from report import locked


def run(early=False):
    namebase = "first" if early else "hand"
    cut = 88 if early else 33
    _, c, _ = locked()
    data = [json.loads(s) for s in (R / (namebase + ".jsonl")).read_text().splitlines()]
    assert (
        len(data)
        == len({(r["seed"], r["shape"], r["i"], r["j"]) for r in data})
        == (144 if early else 432)
    )
    assert all(r["nv"] == 22 for r in data)
    cells = {}
    for r in data:
        free, paid = r["pair"]
        r["gain"] = int(paid["ok"]) - int(free["ok"])
        r["cell"] = (r["shape"], abs(r["obs"][2]) > 0.5) if r["obs"] else None
        if r["seed"] <= cut and r["cell"]:
            cells.setdefault(r["cell"], []).append(r["gain"])
        if not r["obs"]:
            assert free == paid
    look = {}
    records = []
    for cell, x in cells.items():
        m = np.mean(x)
        se = np.std(x) / np.sqrt(len(x))
        u = m + c["z"] * se
        v = m + c["s"] * se
        look[cell] = len(x) >= 8 and u < 0.01 and v <= 0
        records.append(
            {
                "shape": cell[0],
                "large": cell[1],
                "n": len(x),
                "mean": m,
                "upper": u,
                "safety": v,
                "skip": look[cell],
            }
        )
    write(namebase + "_cells.csv", records)
    test = [r for r in data if r["seed"] > cut]
    scores = []
    for name in (
        ["all", "round", "mild", "hex", 99, 110, "static", "switch"]
        if early
        else ["all", "round", "oval", "hex", 44, 55, 66, "static", "switch"]
    ):
        rows = [
            r
            for r in test
            if name
            in ("all", r["shape"], r["seed"], "switch" if r["i"] % 2 else "static")
        ]
        ready = sum(bool(r["obs"]) for r in rows)
        skip = np.array([look.get(r["cell"], False) for r in rows], bool)
        a = np.array([[int(u["ok"]) for u in r["pair"]] for r in rows])
        changes = skip * (a[:, 0] - a[:, 1])
        scores.append(
            {
                "group": name,
                "n": len(rows),
                "eligible": ready,
                "skips": int(skip.sum()),
                "full": int(a[:, 1].sum()),
                "never": int(a[:, 0].sum()),
                "adaptive": int(a[:, 1].sum() + changes.sum()),
                "harm": int((changes < 0).sum()),
                "rescue": int((changes > 0).sum()),
                "useful_skips": int((skip & (a[:, 0] > 0)).sum()),
                "net": (changes + 0.01 * skip).mean(),
            }
        )
        print(name, list(scores[-1].values())[1:])
    write(namebase + ".csv", scores)


if __name__ == "__main__":
    run()
    run(True)
