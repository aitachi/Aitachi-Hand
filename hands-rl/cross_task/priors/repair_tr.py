"""Regenerate the affected grid in a new directory. Keep every historical file."""

import sys
from multiprocessing import Pool

import prior_full as p


def run(pair):
    task, seed = pair
    p.ROOT = p.Path(__file__).resolve().parents[1] / "fix118"
    for m in ("sac_tr", "sac"):
        p.job((task, m, seed, p.BUDGET[task], "cpu"))


if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as pool:
        pool.map(
            run,
            [
                (t, s)
                for t in ("graspseq", "walker", "hopper", "grasp", "nav")
                for s in p.SEEDS
            ],
            chunksize=1,
        )
