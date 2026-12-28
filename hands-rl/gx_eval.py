"""Crossed, paired evaluation. Two independent placements for every shape and friction."""

import sys
from multiprocessing import Pool

from cg import write
from gx import OUT, SEEDS, TEST, PolicyTrial, actor, prepare


def cases(ds):
    return [
        (
            d,
            j,
            51000000 + d * 10000 + j * 1000 + k * 10 + i,
            20,
            "cal",
            "predict",
            shape,
        )
        for d in ds
        for j in range(5)
        for k, shape in enumerate(TEST)
        for i in range(2)
    ]


def trial(job):
    case, name, mode = job
    v = PolicyTrial(mode).run(case, actor(name))
    return [
        v[k]
        for k in (
            "ok",
            "spin",
            "steps",
            "min_pairs",
            "peak",
            "speed",
            "slip",
            "clear",
            "low_mm",
            "alternate",
            "swaps",
            "back",
            "progress",
            "upright",
            "positive_mJ",
            "other",
        )
    ]


def run(ds, policies):
    prepare(ds, TEST)
    batch = cases(ds)
    with Pool(19) as pool:
        for name in policies:
            for mode in ("0", "4"):
                data = pool.map(trial, [(c, name, mode) for c in batch], chunksize=2)
                write(OUT / f"panel_{ds[0]}_{name}_{mode}.json", data)
                print(name, mode, sum(v[0] for v in data), len(batch), flush=True)


if __name__ == "__main__":
    i = int(sys.argv[1])
    ds = [[25, 26, 27], [28, 29], [30, 31]][i]
    run(
        ds,
        ["zero"]
        + [f"{a}_{s}" for s in SEEDS for a in ("ppo", "sac", "td3", "trpo", "mixed")],
    )
