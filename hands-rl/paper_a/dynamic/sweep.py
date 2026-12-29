"""Run all twenty candidates within each leave-two-task-out development fold."""

import json
from itertools import combinations

import numpy as np

from data import PATHS, PRICE, ROOT, TASKS, H, collect, load, subset, write
from policy import NAMES, decide, inputs, train

FIRST = np.array([p[0] for p in PATHS])
SECOND = np.array([p[1] for p in PATHS])
C1 = np.isin(FIRST, ["M", "D"])
C2 = np.isin(SECOND, ["M", "D", "F"])


def values(d, idx, price=PRICE, pilot=H):
    row = np.arange(len(d["y"]))
    active = d["h"][row, idx] > 8
    y = d["y"][row, idx]
    count = C1[idx].astype(float) + (active & C2[idx])
    return y - price * count - pilot * (1 + active.astype(float)), y, count, active


def fixed(d, path, price=PRICE):
    return values(d, np.full(len(d["y"]), PATHS.index(path)), price, 0)[0]


def dev():
    data = load("dev")
    cal = subset(data, data["seed"] < 3100)
    tune = subset(data, data["seed"] >= 3201)
    score = np.full((5, 5, 20), np.nan)
    records = []
    for r in range(1, 21):
        for i, j in combinations(range(5), 2):
            used = [t for k, t in enumerate(TASKS) if k not in (i, j)]
            source = collect(cal, used)
            assert set(source["task"]).isdisjoint({TASKS[i], TASKS[j]})
            rule = train(source, r)
            for outer, inner in ((i, j), (j, i)):
                d = collect(tune, [TASKS[inner]])
                idx = decide(rule, inputs(d))
                net, raw, count, _alive = values(d, idx)
                score[outer, inner, r - 1] = net.mean()
                records.append(
                    {
                        "candidate": r,
                        "name": NAMES[r - 1],
                        "excluded": TASKS[outer],
                        "validation": TASKS[inner],
                        "net": net.mean(),
                        "success": raw.mean(),
                        "requests": count.mean(),
                        "vs_MM": (net - fixed(d, "MM")).mean(),
                        "vs_DD": (net - fixed(d, "DD")).mean(),
                    }
                )
        print(
            r, NAMES[r - 1], round(100 * np.nanmean(score[:, :, r - 1]), 4), flush=True
        )
    assert np.isfinite(score).sum() == 400
    avg = np.nanmean(score, axis=1)
    # Roundoff at 1e-12 cannot change a material decision. Prefer earlier ties.
    best = np.stack([np.round(avg[:, :r], 12).argmax(1) + 1 for r in range(1, 21)])
    out = []
    for r in range(1, 21):
        rr = [x for x in records if x["candidate"] == r]
        row = {
            "round": r,
            "name": NAMES[r - 1],
            "mean_net": avg[:, r - 1].mean(),
            "vs_MM": np.mean([x["vs_MM"] for x in rr]),
            "vs_DD": np.mean([x["vs_DD"] for x in rr]),
            "wins": int((best[r - 1] == r).sum()),
        }
        row.update(dict(zip(TASKS, best[r - 1], strict=True)))
        out.append(row)
    write("development", records)
    write("rounds", out)
    winners = {t: int(i) for t, i in zip(TASKS, best[-1], strict=True)}
    (ROOT / "lock.json").write_text(json.dumps(winners, indent=2) + "\n", newline="\n")
    print(winners)


if __name__ == "__main__":
    dev()
