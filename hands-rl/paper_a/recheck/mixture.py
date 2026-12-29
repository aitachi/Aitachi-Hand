"""Intersect affine lower envelopes on a hypothetical mixture, no refitting."""

import csv
import sys

import numpy as np

from results import NAMES, R, ci, write


def intervals():
    with open("joint_bounds.csv") as f:
        a = list(csv.DictReader(f))
    rows = []
    for d in (0, 4, 8, 12):
        for m in NAMES:
            for h in [0, 1]:
                points = [
                    r
                    for r in a
                    if r["group"] == m
                    and int(r["contact"]) == h
                    and int(r["delay"]) == d
                ]
                assert [r["shock"] for r in points] == ["0", "1"]
                low, high = 0.0, 1.0
                for k in ("success_floor", "saving_floor"):
                    x, y = [float(r[k]) for r in points]
                    if x < 0 and y < 0:
                        high = -1
                    elif x < 0:
                        low = max(low, -x / (y - x))
                    elif y < 0:
                        high = min(high, x / (x - y))
                valid = high >= low
                rows.append(
                    {
                        "delay": d,
                        "method": m,
                        "contact": h,
                        "feasible": valid,
                        "lo": low if valid else "",
                        "hi": high if valid else "",
                        "mid": int(low <= 0.5 <= high),
                    }
                )
    write("intervals.csv", rows)
    return np.array([r["mid"] for r in rows[:10]], bool)


def generate():
    import torch as t

    from agent import act, load
    from evaluation import locked, motors
    from world import simulate

    t.set_default_device("cuda")
    models, c = load(locked())
    lib = motors()
    rng = np.random.default_rng(1909913)
    packs = []
    for k in range(6):
        sample = tuple(x[k * 60 : k * 60 + 60] for x in lib)
        z = t.as_tensor(rng.binomial(1, 0.5, (60, 1024)), dtype=t.float32)
        d = simulate(sample, 1024, 891000 + k, 0.14 * z)
        a = act(models, d, c)
        packs.append(
            {
                "method": d["method"].cpu().numpy(),
                "hit": d["hit"].cpu().numpy(),
                "candidate": a.cpu().numpy(),
                "dy": (d["y"].gather(1, a[:, None]).flatten() - d["y"][:, 2])
                .cpu()
                .numpy(),
                "ds": (d["ok"].gather(1, a[:, None]).flatten() - d["ok"][:, 2])
                .cpu()
                .numpy(),
            }
        )
    np.savez_compressed(
        R / "mid.npz", **{k: np.concatenate([p[k] for p in packs]) for k in packs[0]}
    )


if __name__ == "__main__":
    allow = intervals()
    if "generate" in sys.argv:
        generate()
    d = dict(np.load(R / "mid.npz"))
    active = allow[2 * d["method"] + d["hit"].astype(int)]
    b = 1 - np.array([0, 1, 1, 2])[d["candidate"]]
    rows = []
    for k, mask in [
        ("all", d["method"] >= 0),
        *[(m, d["method"] == i) for i, m in enumerate(NAMES)],
    ]:
        r = {"group": k, "active": active[mask].mean()}
        for metric, v in [
            ("gain", d["dy"] + 0.01 * b),
            ("success", d["ds"]),
            ("saving", b),
        ]:
            r[metric], r[metric + "_lo"], r[metric + "_hi"] = ci(
                (v * active)[mask].astype(float).reshape(24, -1).mean(1)
            )
        rows.append(r)
    write("mid.csv", rows)
