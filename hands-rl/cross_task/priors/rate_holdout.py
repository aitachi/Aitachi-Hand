"""Paired PPO and KL learning-rate adaptation at full budget on new seeds."""

import json
import sys
from multiprocessing import Pool

import adapt
import prior_full as p


def run(key):
    task, seed = key
    p.ROOT = p.Path(__file__).resolve().parents[1] / "rate112"
    p.train.make_algo = adapt.factory
    for method in ("ppo", "drift"):
        dest = p.ROOT / str(p.BUDGET[task]) / f"{task}_{method}_{seed}.json"
        if dest.is_file() and dest.with_suffix(".trace").is_file():
            continue
        if dest.exists():
            raise RuntimeError(f"Missing trace, inspect interrupted result {dest}")
        p.job((task, method, seed, p.BUDGET[task], "cpu"))
        dest.with_suffix(".trace").write_text(
            json.dumps(adapt.current.trace, allow_nan=False)
        )


if __name__ == "__main__":
    keys = [
        (t, s)
        for s in (1411, 1412, 1413)
        for t in ("walker", "graspseq", "hopper", "grasp", "nav")
    ]
    with Pool(int(sys.argv[2])) as pool:
        pool.map(run, keys[int(sys.argv[1]) :: 2], chunksize=1)
