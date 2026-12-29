"""Replication, conditional on fixed calibration. Also check lower calibration budgets."""

import csv
import hashlib
import json
import sys
import tarfile
from itertools import product
from pathlib import Path

import numpy as np
from analyze import (
    ARMS,
    TASKS,
    D,
    bins,
    choose,
    compare,
    evaluate,
    hierarchical,
    load,
    write,
)


def pack(root):
    zz = []
    yy = []
    ll = []
    meta = []
    for t in TASKS:
        for s in range(3201, 3211):
            with np.load(root / f"{t}_ppo_{s}.npz", allow_pickle=False) as w:
                assert w["arms"].tolist() == ARMS
                n, v, d, h = w["meta"]
                meta.append(
                    {
                        "task": t,
                        "method": "ppo",
                        "seed": s,
                        "steps": int(n),
                        "torch": v,
                        "device": d,
                        "sha256": h,
                    }
                )
                zz.append(w["z"])
                yy.append(w["y"])
                ll.append(w["length"])
    write("replication_manifest", meta)
    np.savez_compressed(D / "replication.npz", z=zz, y=yy, length=ll)


def audit(archive, manifest):
    with tarfile.open(D / archive) as f:
        files = {
            Path(x.name).name: x for x in f.getmembers() if x.name.endswith(".npz")
        }
        records = list(csv.DictReader((D / manifest).open()))
        assert len(files) == len(records)
        for r in records:
            name = f"{r['task']}_{r['method']}_{r['seed']}.npz"
            assert (
                hashlib.sha256(f.extractfile(files[name]).read()).hexdigest()
                == r["sha256"]
            )
            target = (
                {
                    "nav": 400000,
                    "hopper": 600000,
                    "grasp": 500000,
                    "graspseq": 800000,
                    "walker": 600000,
                }[r["task"]]
                if r["method"] == "ppo"
                else 16384
            )
            assert int(r["steps"]) == ((target + 16383) // 16384) * 16384


def main():
    z, y = load()
    with np.load(D / "replication.npz", allow_pickle=False) as w:
        z[:, 3:13] = w["z"].reshape(5, 10, 128)
        assert np.isin(w["y"], [0, 1]).all() and (w["length"] > 0).all()
        for q in w["y"], w["length"]:
            assert np.array_equal(q[:, 3], q[:, 12]) and np.array_equal(
                q[:, 9], q[:, 10]
            )
        y[:, 3:13] = w["y"].reshape(5, 10, 13, 128)
    v, k, u = evaluate(z, y, 0, 2, 0.01)
    summary = {}
    for name in ("matched", "measure", "prior", "reject"):
        a = compare(v["gate"], v[name])
        d = a["seed_deltas"]
        flips = np.array(list(product([-1, 1], repeat=10))) @ d
        a["flip_greater"] = np.mean(flips >= sum(d) - 1e-10)
        a["bootstrap95"] = hierarchical(v["gate"] - v[name])
        summary[name] = a
    summary["prior_vs_exact"] = compare(v["prior"], y[:, 3:13, 3])
    summary["early_vs_late"] = compare(y[:, 3:13, 8], y[:, 3:13, 9])
    summary["mean"] = {key: x.mean() for key, x in v.items()}
    summary["mean"].update(buy=(k == 2).mean(), success=u.mean())
    # All alternatives below are diagnostic.
    rows = []
    for mode in ("source", "local"):
        gains = []
        for t, name in enumerate(TASKS):
            keep = [t] if mode == "local" else [j for j in range(5) if j != t]
            reset = np.r_[0:64] if mode == "local" else np.r_[0:8, 32:40]
            x = bins(z[keep, :3][:, :, reset]).ravel()
            val = y[keep, :3, :3][:, :, :, reset].transpose(0, 1, 3, 2).reshape(-1, 3)
            assert len(x) == 192 and len(val) == 192
            q = np.array([val[x == i].mean(0) for i in range(4)])
            assert np.isfinite(q).all()
            act = choose(q, z[t, 3:13], 0.01)
            r = y[t, 3:13, :3].transpose(0, 2, 1)
            net = (
                np.take_along_axis(r, act[..., None], axis=-1)[..., 0]
                - 0.01 * (act == 2)
                - 0.002
            )
            gains.append(net)
            rows.append(
                {
                    "mode": mode,
                    "task": name,
                    "keep": (act == 0).mean(),
                    "reject": (act == 1).mean(),
                    "buy": (act == 2).mean(),
                    "net": net.mean(),
                    "baseline": v["measure"][t].mean(),
                    "primary": v["gate"][t].mean(),
                    "matched": v["matched"][t].mean(),
                }
            )
        summary["mean"][mode] = np.mean(gains)
    write("replication_tasks", rows)
    (D / "replication_tests.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for n in ["matched", "measure", "early_vs_late", "prior_vs_exact"]:
        print(
            n, {k: round(float(v), 5) for k, v in summary[n].items() if np.isscalar(v)}
        )
    print(summary["mean"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        pack(Path(sys.argv[1]))
    audit("actors145.tgz", "manifest.csv")
    audit("replica_weights.tgz", "replication_manifest.csv")
    main()
