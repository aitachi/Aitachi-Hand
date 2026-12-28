"""Paired PPO and KL learning-rate adaptation at full budget on new seeds."""

import json
import sys
from multiprocessing import Pool

import adapt
import prior_full as p


def factory(name, *args):
    obj = adapt.factory(name, *args)
    if name in ("ramp", "mean"):
        update = obj.update

        def scheduled(*args):
            j = len(obj.trace)
            rates = [min(0.0009, 0.0003 * 1.3**i) for i in range(37)]
            for group in obj.opt.param_groups:
                group["lr"] = rates[j] if name == "ramp" else sum(rates) / 37
            return update(*args)

        obj.update = scheduled
    return obj


def run(key):
    task, seed = key
    p.ROOT = p.Path(__file__).resolve().parents[1] / "rate115"
    p.train.make_algo = factory
    for method in ("ppo", "drift", "ramp", "mean"):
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
        pool.map(run, [("walker", s) for s in range(1511, 1519)], chunksize=1)
