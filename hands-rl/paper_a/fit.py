"""Fresh actors. Run with control/ from RLP a4c9d3c on PYTHONPATH."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import train

tasks = ["nav", "hopper", "grasp", "graspseq", "walker"]
methods = ["ppo", "sac", "td3", "trpo", "a2c"]


def jobs(lane):
    return [
        (t, m, s)
        for s in range(3101, 3111)
        for t in tasks
        for m in methods
        if (m in ("sac", "td3")) == (lane == "gpu")
    ]


def fit(key, device):
    t, m, s = key
    path = Path(f"actors/{t}_{m}_{s}.npz")
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True)
    train.ENVS_CFG[t]["eval_every"] = 10**9
    steps = train.ENVS_CFG[t]["total_steps"] if m == "ppo" else 16384
    arrays = {}

    def save(env, reward, algo, dev):
        net = algo.policy_net if m in ("sac", "td3") else algo.policy
        arrays.update(
            {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        )
        return {}

    train.evaluate = save
    start = time.time()
    row = train.run(t, m, "dense", s, steps, "logs", device, True)
    assert (
        arrays
        and row["total_steps"] >= steps
        and all(np.isfinite(v).all() for v in arrays.values())
    )
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        **arrays,
        nsteps=row["total_steps"],
        version=str(torch.__version__),
        device=device,
    )
    tmp.replace(path)
    print(path, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    lane, rank, count = sys.argv[1:]
    torch.set_num_threads(1)
    if lane == "cpu":
        torch.set_num_threads = lambda n: None
    if lane == "gpu":
        torch.cuda.set_per_process_memory_fraction(0.20)
    for job in jobs(lane)[int(rank) :: int(count)]:
        fit(job, "cuda" if lane == "gpu" else "cpu")
