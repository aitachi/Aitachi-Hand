"""Second-pass decisions. Freeze by running 'select' before any external scoring."""

import json
import sys

import numpy as np

from audit import allocate, summarize
from data import PRICE, ROOT, TASKS, H, load, subset, write
from sweep import values


def panel(mode):
    d = load(mode)
    with np.load(ROOT / (mode + "_fusion.npz")) as f:
        for i, p in enumerate(f["paths"][:-2]):
            y = f["y"][:, i].astype(float)
            live = (f["h"][:, i] > 8).astype(float)
            n = float(p[0] != "R") + live * (p[1] in "DMAVTUE")
            fee = H * live * (p[1] in "BS")
            d[p] = np.column_stack([y - PRICE * n - fee, y, n])
            if p == "AS":
                d["live"] = live
        for i, p in enumerate(f["paths"]):
            if p[0] == "A":
                assert np.array_equal(d["live"], f["h"][:, i] > 8)
    return d


def features(d):
    m, sd = d["first"].T
    z = d["z"][:, 1]
    r = abs(np.tanh(z * m / 0.14**2))
    x = np.column_stack(
        [
            np.ones(len(m)),
            abs(m) / 0.2,
            sd / 0.1,
            abs(z) / 0.2,
            r,
            d["x"],
            m**2 * (1 - r**2) / 0.04,
        ]
    )
    return x.clip(-3, 3), r


def screened(cal):
    skip = []
    static = {}
    for t in TASKS:
        mask = cal["task"] == t
        diff = (cal["DD"][mask, 0] - cal["RR"][mask, 0]).reshape(3, 128).mean(1)
        if diff.mean() + diff.std(ddof=1) / np.sqrt(3) < 0:
            skip.append(t)
        static[t] = max(
            [k for k in cal if len(k) == 2 and k.isupper()],
            key=lambda k: cal[k][mask, 0].mean(),
        )
    return skip, static


def ridge(cal, mask, x, penalty):
    x0 = features(cal)[0][mask]
    gain = (cal["AT"][:, 1] - cal["AS"][:, 1])[mask]
    reg = np.eye(x0.shape[1]) * penalty
    reg[0, 0] = 1
    return x @ np.linalg.solve(x0.T @ x0 + reg, x0.T @ gain)


def apply(cal, d, k, tau=0.5):
    skip, _ = screened(cal)
    avoid = np.isin(d["task"], skip) & (k >= 9)
    if k in [0, 1, 2, 3, 4, 9, 10, 11]:
        path = {
            0: "DD",
            1: "AS",
            2: "AB",
            3: "VS",
            4: "VB",
            9: "AS",
            10: "AT",
            11: "VT",
        }[k]
        res = np.where(avoid[:, None], d["RR"], d[path]).T
        return res, res.copy()
    x, r = features(d)
    if k in range(13, 17):
        refresh = np.zeros(len(x), bool)
        for task in TASKS:
            fit = (cal["live"] > 0) & (
                (cal["task"] == task)
                if k in (15, 16)
                else np.ones(len(cal["task"]), bool)
            )
            m = d["task"] == task
            gain = ridge(cal, fit, x[m], 8 if k == 13 else 80)
            if k == 16:
                gain = np.minimum.reduce(
                    [
                        ridge(cal, fit & (cal["seed"] != s), x[m], 80)
                        for s in np.unique(cal["seed"])
                    ]
                )
            refresh[m] = gain > PRICE
    elif k == 8:
        refresh = d["first"][:, 0] ** 2 * (1 - r**2) > 0.012
    else:
        refresh = r < {5: 0.25, 6: 0.5, 7: 0.75, 12: 0.5}.get(k, tau)
    live = (d["live"] == 1) & ~avoid
    refresh &= live
    # Cost of pilot 2 already included in AS. Even AT must now pay for it.
    extra = d["AT"] - d["AS"]
    extra[:, 0] -= H * d["live"]
    base = np.where(avoid[:, None], d["RR"], d["AS"])
    res = base + refresh[:, None] * extra
    fractions = refresh.reshape(-1, 128).sum(1) / np.maximum(
        1, live.reshape(-1, 128).sum(1)
    )
    expected = base + np.repeat(fractions, 128)[:, None] * live[:, None] * extra
    assert np.isclose(expected[:, 2].sum(), res[:, 2].sum())
    return res.T, expected.T


def development():
    d = panel("dev")
    return subset(d, d["seed"] < 3100), subset(d, d["seed"] > 3200)


def select():
    cal, d = development()
    tau = 0.5
    best = (0, 0.5, d["DD"][:, 0].mean())
    rows = []
    for k in range(1, 21):
        tries = [tau]
        if k >= 17:
            delta = 2.0 ** (15 - k)
            tries.extend([tau - delta, tau + delta])
        trials = [apply(cal, d, k, v)[0] for v in tries]
        scores = [a[0].mean() for a in trials]
        j = int(np.argmax(np.round(scores, 12)))
        tau = tries[j]
        if scores[j] > best[2] + 1e-12:
            best = k, tau, scores[j]
        rows.append(
            {
                "iteration": k,
                "threshold": tau if k >= 17 else "",
                "net": scores[j],
                "minus": scores[1] if len(scores) > 1 else "",
                "plus": scores[2] if len(scores) > 1 else "",
                "raw": trials[j][1].mean(),
                "requests": trials[j][2].mean(),
                "incumbent": best[0],
                "best_net": best[2],
            }
        )
        print(k, round(scores[j], 6), best[0], tau)
    write("refinements", rows)
    skip, static = screened(cal)
    lock = {
        "k": best[0],
        "tau": best[1],
        "dynamic_tau": tau,
        "skip": skip,
        "static": static,
    }
    (ROOT / "refined.json").write_text(json.dumps(lock, indent=2) + "\n", newline="\n")


def score(mode):
    cal, _ = development()
    d = panel(mode)
    lock = json.loads((ROOT / "refined.json").read_text())
    skip, static = screened(cal)
    assert lock["skip"] == skip and lock["static"] == static
    res = {k: d[k].T for k in d if len(k) == 2 and k.isupper()}
    res["static"] = np.stack([d[static[t]][i] for i, t in enumerate(d["task"])]).T
    res["nested"] = np.stack(values(d, allocate(cal, d))[:3])
    res["refined"], res["shuffle"] = apply(cal, d, lock["k"], lock["tau"])
    res["dynamic"], res["random_time"] = apply(cal, d, 20, lock["dynamic_tau"])
    for k in range(9, 12):
        res["screen_" + ["AS", "AT", "VT"][k - 9]] = apply(cal, d, k)[0]
    summarize(mode + "_refined", d, res, "refined")
    summarize(
        mode + "_timing",
        d,
        {
            k: res[k]
            for k in [
                "dynamic",
                "screen_AS",
                "screen_AT",
                "DD",
                "static",
                "random_time",
            ]
        },
        "dynamic",
    )
    rows = []
    for k in range(1, 21):
        import csv

        with (ROOT / "refinements.csv").open() as h:
            threshold = list(csv.DictReader(h))[k - 1]["threshold"]
        v, _ = apply(cal, d, k, float(threshold or 0.5))
        rows.append(
            {
                "iteration": k,
                "net": v[0].mean(),
                "raw": v[1].mean(),
                "requests": v[2].mean(),
            }
        )
    write(mode + "_iterations", rows)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "select":
            select()
        else:
            score(name)
