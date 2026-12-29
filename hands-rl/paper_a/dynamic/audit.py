"""Frozen outer folds, paired contrasts and conditional randomization."""

import itertools
import json

import numpy as np
from scipy.stats import t

from data import METH, PATHS, PRICE, ROOT, TASKS, F, H, load, subset, write
from policy import decide, inputs, train
from sweep import FIRST, SECOND, values


def allocate(cal, d, price=PRICE, scale=1.0):
    winners = json.loads((ROOT / "lock.json").read_text())
    idx = np.empty(len(d["y"]), int)
    for task in TASKS:
        mask = d["task"] == task
        rule = train(subset(cal, cal["task"] != task), winners[task], price)
        x = inputs(subset(d, mask))
        x["z"] *= scale
        idx[mask] = decide(rule, x)
    return idx


def shuffle(d, idx, price=PRICE):
    # Conditional expectation over uniform permutations of live tail decisions.
    net, raw, count, active = values(d, idx, price)
    out = np.column_stack([net, raw, count])
    for start in range(0, len(idx), 128):
        for options in F:
            rows = np.arange(start, start + 128)
            rows = rows[active[rows] & np.isin(idx[rows], options)]
            if len(rows):
                p, n = np.unique(idx[rows], return_counts=True)
                out[rows, 1] = d["y"][np.ix_(rows, p)] @ (n / len(rows))
                out[rows, 2] = count[rows].mean()
                out[rows, 0] = out[rows, 1] - 2 * H - price * out[rows, 2]
    assert np.isclose(out[:, 2].mean(), count.mean())
    return out.T


def interval(diff):
    assert diff.shape == (10,)
    mean = diff.mean()
    se = diff.std(ddof=1) / np.sqrt(10)

    def greater(x):
        return t.sf(x / se, 9) if se else float(x <= 0)

    signs = np.array(list(itertools.product([-1, 1], repeat=10)))
    boot = np.random.default_rng(146).choice(diff, (20000, 10)).mean(1)
    return {
        "delta": mean,
        "se": se,
        "lo": mean - t.ppf(0.975, 9) * se,
        "hi": mean + t.ppf(0.975, 9) * se,
        "p": greater(mean),
        "tost": max(greater(mean + 0.02), greater(0.02 - mean)),
        "flip": np.mean(signs @ diff / 10 >= mean - 1e-12),
        "bootlo": np.quantile(boot, 0.025),
        "boothi": np.quantile(boot, 0.975),
    }


def summarize(mode, d, res, label):
    rows, contrasts, paired = [], [], []
    seeds = np.unique(d["seed"])

    def groups():
        yield "all", np.ones(len(d["seed"]), bool)
        for key, keys in [("task", TASKS), ("method", METH)]:
            for name in keys:
                yield name, d[key] == name
        yield "steady", d["group"] < 4
        yield "switch", d["group"] >= 4
        yield "high", d["group"] % 4 >= 2
        yield "low", d["group"] % 4 < 2
        yield "positive", d["group"] % 2 == 0
        yield "negative", d["group"] % 2 == 1
        for task in TASKS:
            for method in METH:
                yield task + "_" + method, (d["task"] == task) & (d["method"] == method)

    for group, sel in groups():
        if not sel.any():
            continue
        masks = [sel & (d["seed"] == s) for s in seeds]
        assert len({mask.sum() for mask in masks}) == 1
        grouped = {}
        for name, v in res.items():
            arr = np.array([v[:, mask].mean(1) for mask in masks])
            grouped[name] = arr
            net, raw, requests = arr.mean(0)
            rows.append(
                {
                    "group": group,
                    "policy": name,
                    "net": net,
                    "success": raw,
                    "requests": requests,
                }
            )
            if group == "all":
                for s, (n, r, c) in zip(seeds, arr, strict=True):
                    paired.append(
                        {
                            "seed": s,
                            "policy": name,
                            "net": n,
                            "success": r,
                            "requests": c,
                        }
                    )
        for name, arr in grouped.items():
            if name == label or (
                group != "all"
                and name not in ["MM", "DD", "shuffle", "static", "nested"]
            ):
                continue
            for j, k in enumerate(["net", "success"]):
                contrasts.append(
                    dict(
                        group=group,
                        base=name,
                        metric=k,
                        **interval(grouped[label][:, j] - arr[:, j]),
                    )
                )
    write(mode + "_means", rows)
    write(mode + "_paired", paired)
    write(mode + "_intervals", contrasts)


def score(mode):
    d = load(mode)
    dev = load("dev")
    cal = subset(dev, dev["seed"] < 3100)
    idx = allocate(cal, d)
    live = values(d, idx)[3]
    res = {
        p: np.stack(values(d, np.full(len(idx), i), pilot=0)[:3])
        for i, p in enumerate(PATHS)
    }
    res.update(nested=np.stack(values(d, idx)[:3]), shuffle=shuffle(d, idx))
    summarize(mode, d, res, "nested")
    rows = []
    for task in TASKS:
        sel = d["task"] == task
        for stage, actions in enumerate([FIRST, SECOND]):
            mask = sel if stage == 0 else sel & live
            for action in "PRMDCF":
                rows.append(
                    {
                        "task": task,
                        "stage": stage + 1,
                        "action": action,
                        "n": mask.sum(),
                        "fraction": (actions[idx[mask]] == action).mean(),
                    }
                )
    write(mode + "_actions", rows)
    rows = []
    for p, z in [(p, 1.0) for p in [0, 0.005, 0.01, 0.02, 0.05]] + [
        (PRICE, 0.0),
        (PRICE, -1.0),
    ]:
        ids = allocate(cal, d, p, z)
        net, raw, count, _ = values(d, ids, p)
        rows.append(
            dict(
                price=p,
                pilot_scale=z,
                net=net.mean(),
                success=raw.mean(),
                requests=count.mean(),
                **{
                    q: (net - res[q][1] + p * res[q][2]).mean()
                    for q in ["MM", "DD", "RR", "MC"]
                },
            )
        )
    write(mode + "_stress", rows)


if __name__ == "__main__":
    import sys

    for mode in sys.argv[1:]:
        score(mode)
