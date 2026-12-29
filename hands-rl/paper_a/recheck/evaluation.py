"""Calibrate on iid draws from a fixed motor library, evaluate separate paired blocks."""

import csv
import json

import numpy as np
import torch as t
from scipy.stats import beta

from agent import act, learn, load
from freeze import Path, digest
from world import NAMES, R, library, simulate


def locked():
    card = json.loads(Path("lock.json").read_text())
    for name, s in card["hashes"].items():
        assert digest(Path(name)) == s, name
    return card["winner"]


def motors():
    parts = []
    for i in range(1, 25):
        with np.load(R / f"test{i}.npz") as f:
            assert (f["seed"] == 9000 + i).all() and f["kl"].max() <= 0.010001
            assert np.array_equal(f["method"], np.repeat(np.arange(5), 3))
            parts.append(tuple(t.as_tensor(f[k]) for k in ("task", "method", "w")))
    return tuple(t.cat(x) for x in zip(*parts, strict=True))


def write(name, rows):
    with open(name, "w", newline="") as f:
        q = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        q.writeheader()
        q.writerows(rows)


def cp(counts):
    # 10 cells and two one-sided binomial limits per cell
    tol = 0.05 / 20
    rows = []
    for j, (n, h, r) in enumerate(counts):
        U = beta.ppf(1 - tol, h + 1, n - h) if h < n else 1.0
        L = beta.ppf(tol, r, n - r + 1) if r > 0 else 0.0
        rows.append(
            {
                "group": NAMES[j // 2],
                "contact": j % 2,
                "n": n,
                "harm": h,
                "rescue": r,
                "upper": U,
                "lower": L,
                "success_floor": L - U,
                "allow": int(L >= U),
            }
        )
    return rows


@t.no_grad()
def calibrate(lib, models, c):
    tally = t.zeros((10, 3), dtype=t.long)
    parts = []
    for i in range(48):
        t.manual_seed(606000 + i)
        idx = t.randint(0, len(lib[0]), (65536,))
        d = simulate(tuple(x[idx] for x in lib), 1, 607000 + i)
        cell = d["method"] * 2 + d["hit"].long()
        a = act(models, d, c)
        diff = d["ok"].gather(1, a[:, None]).flatten() - d["ok"][:, 2]
        u = t.stack([t.ones_like(cell), diff < 0, diff > 0], 1).long()
        tally.index_add_(0, cell, u)
        parts.append(t.stack([cell, diff.long() + 1], 1).byte().cpu().numpy())
    # Counts per independent simulation batch suffice for a reproducible CP check.
    counts = np.stack(
        [
            np.bincount(arr[:, 0] * 3 + arr[:, 1], minlength=30).reshape(10, 3)
            for arr in parts
        ]
    )
    np.save(R / "counts.npy", counts)
    rows = cp(tally.cpu().numpy())
    write("calibration.csv", rows)
    return t.tensor([r["allow"] for r in rows]).bool()


def ablate(i, c):
    d = simulate(library(f"fit{i}"), c["n"], 155000 + i)
    variants = {
        "no_cvar": {"risk": 0, "penalty": 0},
        "no_success": {"success": 0, "dual": 0},
        "no_constraints": {"success": 0, "dual": 0, "risk": 0, "penalty": 0},
        "no_innovation": {"blind": 1},
    }
    for name, change in variants.items():
        t.manual_seed(165000 + i)
        option = {**c, **change}
        model, curve = learn(d, option)
        np.savez(
            R / f"{name}.npz",
            curve=curve.cpu().numpy(),
            **{
                f"p{k}": p.detach().cpu().numpy()
                for k, p in enumerate(p for m in model for p in m.parameters())
            },
        )
        yield name, model, option


@t.no_grad()
def panel(filename, lib, strategies, allow, shock, seed):
    n = 1024
    pieces = []
    for chunk in range(6):
        sample = tuple(x[chunk * 60 : chunk * 60 + 60] for x in lib)
        d = simulate(sample, n, seed + chunk, shock)
        res = {k: d[k] for k in ["method", "task", "hit", "event", "y", "ok"]}
        res["seed"] = t.arange(9001 + chunk * 4, 9005 + chunk * 4).repeat_interleave(
            n * 15
        )
        for name, (model, c) in strategies.items():
            res[name] = act(model, d, c).byte()
        res["screened"] = t.where(
            allow[d["method"] * 2 + d["hit"].long()], res["candidate"], 2
        )
        pieces.append({k: x.cpu().numpy() for k, x in res.items()})
    data = {k: np.concatenate([a[k] for a in pieces]) for k in pieces[0]}
    np.savez_compressed(R / filename, **data)


if __name__ == "__main__":
    t.set_default_device("cuda")
    lib = motors()
    i = locked()
    model, c = load(i)
    allow = calibrate(lib, model, c)
    print("mask", allow, flush=True)
    models = {"candidate": (model, c)}
    panel("main.npz", lib, models, allow, 0.14, 711000)
    panel("unchanged.npz", lib, models, allow, 0.0, 712000)
    for key, m, opt in ablate(i, c):
        print(key, flush=True)
        models[key] = (m, opt)
    panel("full.npz", lib, models, allow, 0.14, 711000)
