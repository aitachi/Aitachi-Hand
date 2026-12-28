"""Separate hardware replay from retraining with portable numerical fixtures."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import train
from algos import make_algo
from configs import BASE
from stage import reset

D = Path(__file__).resolve().parents[1] / "fixture"
D.mkdir(exist_ok=True)
torch.set_num_threads(2)


@torch.no_grad()
def replay(seed, device, model=None):
    env, obs = reset("hopper", seed, 128, 1, device)
    path = D / f"{seed}.npz"
    if model is not None:
        np.savez_compressed(
            path,
            **{k: v.cpu().numpy() for k, v in model.policy_net.state_dict().items()},
            q=env.q.cpu().numpy(),
            qd=env.qd.cpu().numpy(),
        )
    with np.load(path, allow_pickle=False) as z:
        model = make_algo("sac", env.obs_dim, env.act_dim, device, BASE)
        model.policy_net.load_state_dict(
            {
                k: torch.tensor(z[k], device=device)
                for k in model.policy_net.state_dict()
            }
        )
        env.q.copy_(torch.tensor(z["q"], device=device))
        env.qd.copy_(torch.tensor(z["qd"], device=device))
        env.x0.copy_(env.q[:, 0])
    obs = env.observe()
    live = torch.ones(128, device=device, dtype=torch.bool)
    success = torch.zeros(128, device=device)
    length = success.clone()
    for i in range(env.max_steps):
        a = model.policy_net(obs).chunk(2, -1)[0].tanh()
        if i == 0:
            first = a.cpu().tolist()
        obs, _, done, info = env.step(a)
        length += live
        success = torch.where(done & live, info["episode_success"].float(), success)
        live &= ~done
    assert not live.any()
    return [first, success.cpu().tolist(), length.cpu().tolist()]


if __name__ == "__main__":
    kind = sys.argv[1]
    results = {}
    for seed in [101, 202, 303]:
        if kind == "fit":

            def capture(env, reward, model, dev, seed=seed):
                _, ok, _ = replay(seed, "cpu", model)
                return {"eval_success": sum(ok) / len(ok)}

            train.evaluate = capture
            train.run(
                "hopper", "sac", "dense", seed, 16384, str(D / "raw"), "cpu", True
            )
        else:
            results[seed] = replay(seed, sys.argv[2])
        print(seed, flush=True)
    if results:
        (D / f"{kind}.json").write_text(json.dumps(results, allow_nan=False))
