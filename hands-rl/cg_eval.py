"""Deterministic feedback evaluation with a single fixed pose per episode."""

import sys
from multiprocessing import Pool

import numpy as np

from cg import write
from cg_core import OUT, SEEDS, TEST, TRAIN, Bank, actor, cases, read, shortlist

bank = Bank()


def run_task(job):
    method, seed, split, platform = job
    name = f"{platform}_{split}_{method}_{seed}"
    policy = None
    pose = shortlist()[0]
    mode = "full"
    if method in ("ik", "fixed", "prior", "servo"):
        if method == "prior":
            pose = 1
        if method != "servo":
            mode = "zero"
    else:
        variant = method if method in ("sequential", "raw", "reward") else "joint"
        tag = OUT / f"{variant}_{seed}"
        policy = actor(tag.with_suffix(".npz"))
        if method != "freeze":
            pose = read(tag.with_suffix(".json"))["pose"]
        if method in ("raw", "dynamic", "phase"):
            mode = method
    rows = []
    stored = set()
    fixed = {}
    for c in cases(split):
        d, j, _ = c
        if method == "fixed":
            if d not in fixed:
                bank.reset((d, 0, 0), pose)
                e = bank.e
                e.reset(0)
                for _ in range(20):
                    if e.step(np.zeros(3))[2]:
                        break
                if e.i != 4060:
                    # Extend an early stopped nominal sequence by holding its last target.
                    e.command[e.i :] = e.command[e.i - 1]
                fixed[d] = e.command.copy()
            bank.pool[d].fixed = fixed[d]
        record = None
        if (
            split == "test"
            and seed == 11
            and method == "joint"
            and platform == "linux"
            and j == 0
            and d not in stored
        ):
            record = OUT / f"trace_{d}.npz"
            stored.add(d)
        rows.append(bank.run(c, pose, policy, mode, record))
        bank.e.fixed = None
    write(OUT / f"{name}.json", rows)
    print(name, sum(r["ok"] for r in rows), flush=True)


def launch(jobs, workers):
    if sys.platform == "linux":
        for d in TRAIN + TEST:
            bank.reset((d, 0, 1), 14)
    with Pool(workers) as pool:
        pool.map(run_task, jobs, chunksize=1)


if __name__ == "__main__":
    platform = sys.argv[1]
    tasks = []
    for token in sys.argv[3:]:
        method, n = token.split("/")
        tasks.extend((method, seed, "test", platform) for seed in SEEDS[: int(n)])
    launch(tasks, int(sys.argv[2]))
