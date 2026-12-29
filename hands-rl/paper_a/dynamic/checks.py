"""Counterfactual access tests and binary provenance."""

import csv
import hashlib
import sys
import tarfile

import numpy as np

from audit import allocate, shuffle
from data import METH, PATHS, PRICE, ROOT, TASKS, H, load, subset
from policy import decide, inputs, train
from sweep import FIRST, values


def access():
    d = load("dev")
    cal = subset(d, d["seed"] < 3100)
    test = subset(d, d["seed"] == 3201)
    for r in range(1, 21):
        rule = train(cal, r)
        x = inputs(test)
        out = decide(rule, x)
        other = {k: v.copy() for k, v in x.items()}
        other["z"][:, 1] = -3.0
        other["mid"][:] = 13.0
        other["first"][:] = 2.0
        assert np.array_equal(FIRST[out], FIRST[decide(rule, other)])
        for j, a in enumerate("PRMD"):
            other["mid"][:, j] = x["mid"][:, j]
            other["mid"][FIRST[out] != a, j] = 8.0
        other["first"][np.isin(FIRST[out], ["M", "D"])] = x["first"][
            np.isin(FIRST[out], ["M", "D"])
        ]
        other["z"][:] = x["z"]
        assert np.array_equal(out, decide(rule, other))
    idx = allocate(cal, test)
    shuffle(test, idx)
    for n in [7, 8, 9]:
        fake = {"y": np.ones((1, 22)), "h": np.array([[n] * 22])}
        net, _, c, _ = values(fake, np.array([PATHS.index("DD")]))
        assert c[0] == 1 + (n > 8) and np.isclose(net[0], 1 - c[0] * (PRICE + H))
    print("Pass: 20 masked-input checks, allocation, terminal fees")


def archive(modes):
    wanted = {}
    for mode in modes:
        load(mode)
        rows = list(csv.DictReader((ROOT / (mode + "_manifest.csv")).open()))
        seeds = {
            "test": range(3101, 3111),
            "confirm": range(3301, 3311),
            "dev": [*range(3001, 3004), *range(3201, 3211)],
        }[mode]
        assert [(r["task"], int(r["seed"]), r["method"]) for r in rows] == [
            (t, s, m)
            for t in TASKS
            for s in seeds
            for m in (METH if mode == "test" else ["ppo"])
        ]
        for r in rows:
            fn = "{task}_{method}_{seed}.npz".format(**r)
            assert fn not in wanted
            wanted[fn] = r["sha"]
    seen = set()
    for file in [
        ROOT.parent / "actors145.tgz",
        ROOT.parent / "replica_weights.tgz",
        *sorted(ROOT.glob("weights*.tgz")),
    ]:
        with tarfile.open(file) as stream:
            for entry in stream:
                fn = entry.name.split("/")[-1]
                if fn not in wanted:
                    continue
                if file.parent != ROOT and "_ppo_" not in fn:
                    continue
                assert fn not in seen
                assert (
                    hashlib.sha256(stream.extractfile(entry).read()).hexdigest()
                    == wanted[fn]
                ), fn
                seen.add(fn)
    assert seen == set(wanted), sorted(set(wanted) - seen)[:3]
    print("Pass:", len(seen), "numeric policy hashes")


if __name__ == "__main__":
    access()
    archive(sys.argv[1:] or ["dev", "test", "confirm"])
