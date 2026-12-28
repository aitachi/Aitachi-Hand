"""Paired full budget study. Drift uses identical PPO initialization."""

import sys
from multiprocessing import Pool

import adapt
import stage
from algos import make_algo

budget = {t: v["total_steps"] for t, v in stage.ENVS_CFG.items()}


def run(x):
    t, m, s = x
    stage.train.make_algo = adapt.factory if m == "drift" else make_algo
    stage.job((t, m, s, budget[t], "cpu"))


if __name__ == "__main__":
    todo = [
        (t, m, s)
        for s in [101, 202, 303, 404, 505]
        for t in budget
        for m in ("ppo", "drift", "trpo")
    ]
    with Pool(int(sys.argv[1])) as p:
        p.map(run, todo[int(sys.argv[2]) :: 2], chunksize=1)
