"""Post-update action-distribution drift controls the next learning rate."""

import json
import math
from multiprocessing import Pool
from pathlib import Path

import torch
import train
from algos import make_algo
from algos.nets import gaussian_kl
from configs import ENVS_CFG


def factory(name, *args):
    obj = make_algo("ppo", *args)
    obj.trace = []
    update = obj.update

    def monitored(rollout, last):
        obs = rollout.obs.flatten(0, 1)
        with torch.no_grad():
            old = obj.policy.dist_params(obs)
        values = update(rollout, last)
        with torch.no_grad():
            delta = gaussian_kl(*old, *obj.policy.dist_params(obs)).mean().item()
        lr = obj.opt.param_groups[0]["lr"]
        obj.trace.append([lr, delta])
        if name == "drift":
            scale = max(0.7, min(1.3, math.sqrt(0.02 / max(delta, 1.0e-8))))
            for group in obj.opt.param_groups:
                group["lr"] = max(7.5e-5, min(9.0e-4, lr * scale))
        return values

    obj.update = monitored
    global current
    current = obj
    return obj


def job(key):
    task, seed, method = key
    train.make_algo = factory
    ENVS_CFG[task]["eval_every"] = 10**9
    dest = Path(__file__).resolve().parents[1] / "drift"
    r = train.run(task, method, "dense", seed, 131072, str(dest), "cpu", True)
    assert len(current.trace) == 8
    (dest / task / f"{method}_{seed}.trace").write_text(json.dumps(current.trace))
    print(task, seed, method, r["eval_success"], flush=True)


if __name__ == "__main__":
    with Pool(10) as pool:
        pool.map(
            job,
            [
                (t, s, a)
                for s in [11, 22, 33]
                for t in ENVS_CFG
                for a in ["ppo", "drift"]
            ],
            chunksize=1,
        )
