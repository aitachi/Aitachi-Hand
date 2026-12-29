"""Full native interaction budgets, numeric policy checkpoints, no selection on rewards."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import train

TASKS = ["nav", "hopper", "grasp", "graspseq", "walker"]
SEEDS = range(3101, 3111)


def jobs(lane):
    return [
        (t, m, s)
        for s in SEEDS
        for t in TASKS
        for m in (("trpo", "a2c") if lane == "cpu" else ("sac", "td3"))
    ]


def fit(key, device):
    t, m, s = key
    fn = Path(f"models/{t}_{m}_{s}.npz")
    if fn.exists():
        return
    fn.parent.mkdir(exist_ok=True)
    train.ENVS_CFG[t]["eval_every"] = 10**9
    budget = train.ENVS_CFG[t]["total_steps"]
    arr = {}

    def save(env, reward, model, dev):
        net = model.policy_net if m in ("sac", "td3") else model.policy
        arr.update({k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
        if m in ("sac", "td3"):
            updates = (model._steps_collected // 64 - 62) * 16
            assert (
                int(model.opt_q.state[next(iter(model.q1.parameters()))]["step"])
                == updates
            )
            assert int(
                model.opt_pi.state[next(iter(net.parameters()))]["step"]
            ) == updates // (2 if m == "td3" else 1)
            arr["updates"] = updates
        return {}

    train.evaluate = save
    start = time.time()
    print("START", fn, flush=True)
    row = train.run(t, m, "dense", s, budget, "logs", device, True)
    assert (
        arr
        and row["total_steps"] >= budget
        and all(np.isfinite(v).all() for v in arr.values())
    )
    tmp = fn.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        **arr,
        nsteps=row["total_steps"],
        version=str(torch.__version__),
        device=device,
    )
    tmp.replace(fn)
    print("DONE", fn, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    lane, rank, count = sys.argv[1:4]
    torch.set_num_threads(1)
    if lane == "cpu":
        torch.set_num_threads = lambda n: None
    else:
        torch.cuda.set_per_process_memory_fraction(0.22)
        from graph import install

        install()
    work = jobs(lane)[int(rank) :: int(count)]
    if len(sys.argv) > 4:
        work = [jobs(lane)[int(i)] for i in sys.argv[4:]]
    for key in work:
        fit(key, "cpu" if lane == "cpu" else "cuda")
