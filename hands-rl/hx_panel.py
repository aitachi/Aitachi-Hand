"""One independent panel, shared interventions, outcomes stored with case keys."""

import sys
from multiprocessing import Pool

import gx
from cg import write
from gx_eval import cases
from hx import OUT
from hx_force import Force

SEEDS = [11, 22, 33, 44]
ALG = ["ppo", "sac", "td3", "trpo"]
NAMES = ["base", "zero"] + [f"{a}_{s}" for s in SEEDS for a in ALG]


def panel():
    return [
        (d, j, s + 15000000, l, k, h, a) for d, j, s, l, k, h, a in cases(range(25, 32))
    ]


def trial(job):
    c, name = job
    if name == "base":
        return gx.PolicyTrial("4").run(c)
    return Force().run(c, gx.actor(name, OUT))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    gx.prepare(range(25, 32), gx.TEST)
    with Pool(18) as pool:
        for name in sys.argv[1:] or NAMES:
            path = OUT / f"test_{name}.json"
            rows = pool.map(trial, [(c, name) for c in panel()], chunksize=2)
            write(path, rows)
            print(name, sum(r["ok"] for r in rows), flush=True)
