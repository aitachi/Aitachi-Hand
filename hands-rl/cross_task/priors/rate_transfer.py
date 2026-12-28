"""Paired PPO and KL learning-rate adaptation at full budget on new seeds."""

import json
import sys
from multiprocessing import Pool

import adapt
import prior_full as p


def factory(name, *args):
    obj = adapt.factory(name, *args)
    if name == "ramp":
        update = obj.update

        def scheduled(*args):
            j = len(obj.trace)

            for group in obj.opt.param_groups:
                group["lr"] = min(0.0009, 0.0003 * 1.3**j)
            return update(*args)

        obj.update = scheduled
    return obj


def run(key):
    task, seed = key
    p.ROOT = p.Path(__file__).resolve().parents[1] / "rate117"
    p.train.make_algo = factory
    for method in ("drift", "ramp"):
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
    with Pool(int(sys.argv[1])) as pool:
        pool.map(
            run,
            [
                (t, s)
                for s in (1611, 1612)
                for t in ("graspseq", "walker", "hopper", "grasp", "nav")
            ],
            chunksize=1,
        )
