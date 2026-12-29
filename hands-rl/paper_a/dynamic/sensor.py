"""Stress replay only. Separate from policy development and confirmation."""

import sys
from pathlib import Path

CONDITIONS = ["noisy", "offset", "drop", "stale"]


def simulate(rank, n, prefix=""):
    from branches import TASKS, run, torch

    torch.set_num_threads(1)
    jobs = [(t, s, c) for s in range(3101, 3111) for t in TASKS for c in CONDITIONS]
    for t, s, c in jobs[rank::n]:
        run(t, "ppo", s, prefix + c)


def evaluate():
    import numpy as np

    from audit import allocate, interval
    from data import PATHS, load, subset, write
    from sweep import values

    dev = load("dev")
    cal = subset(dev, dev["seed"] < 3100)
    test = load("test")
    nom = subset(test, test["method"] == "ppo")
    rows = []
    for name in ["nominal", *CONDITIONS]:
        d = nom if name == "nominal" else load(name)
        for k in ["x", "z", "seed", "task"]:
            assert np.array_equal(d[k], nom[k])
        for p in ["RR", "PP", "XX"]:
            i = PATHS.index(p)
            for k in ["y", "h"]:
                assert np.array_equal(d[k][:, i], nom[k][:, i])
        idx = allocate(cal, d)
        net, raw, count, _ = values(d, idx)
        for p in ["MM", "DD", "RR", "MC"]:
            ref = values(d, np.full(len(idx), PATHS.index(p)), pilot=0)[0]
            diff = (net - ref).reshape(5, 10, 128).mean((0, 2))
            rows.append(
                dict(
                    condition=name,
                    base=p,
                    reference=ref.mean(),
                    nested=net.mean(),
                    success=raw.mean(),
                    requests=count.mean(),
                    **interval(diff),
                )
            )
    write("sensor_effects", rows)


if __name__ == "__main__":
    if sys.argv[1] == "fusion":
        simulate(int(sys.argv[2]), int(sys.argv[3]), "fusion_")
    elif sys.argv[1] == "simulate":
        simulate(*map(int, sys.argv[2:]))
    elif sys.argv[1] == "pack":
        from data import pack

        for c in CONDITIONS:
            pack(Path(sys.argv[2]) / c, c)
    else:
        assert sys.argv[1] == "evaluate"
        evaluate()
