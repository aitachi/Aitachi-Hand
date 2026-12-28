"""Separate hardware replay from retraining with portable numerical fixtures."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from algos import make_algo
from configs import BASE
from stage import reset

D = Path(__file__).resolve().parents[1] / "fixture"
D.mkdir(exist_ok=True)
torch.set_num_threads(2)


@torch.no_grad()
def replay(seed, device, qdelta):
    env, obs = reset("hopper", seed, 128, 1, device)
    path = D / f"{seed}.npz"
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
        env.q[:, 2] += torch.tensor(qdelta, device=device)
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
    results = {}
    repeat = "--repeat" in sys.argv
    for seed in (202,) if repeat else (101, 202, 303):
        shift = (
            np.random.default_rng(105000 + seed).choice([-1, 1], 128).astype(np.float32)
        )
        for level in (0.3,) if repeat else (0.1, 0.2, 0.3):
            _, ok, length = replay(seed, "cpu", shift * level)
            results[f"{seed}_{level}"] = [ok, length] + (
                [(shift * level).tolist()] if repeat else []
            )
    tag = "repeat" if repeat else "tilt"
    (D / f"{tag}_{sys.argv[1]}.json").write_text(json.dumps(results, allow_nan=False))
