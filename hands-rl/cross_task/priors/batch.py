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
def replay(seed, device, qdelta, mode):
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
    live = torch.ones(128, dtype=torch.bool)
    ok = torch.zeros(128)
    lengths = ok.clone()
    for t in range(env.max_steps):
        a = torch.cat(
            [model.policy_net(q).chunk(2, -1)[0].tanh() for q in obs.split(mode)]
        )
        if t == 0:
            first = a.tolist()
        obs, _, done, info = env.step(a)
        lengths += live
        ok = torch.where(live & done, info["episode_success"].float(), ok)
        live &= ~done
        if not live.any():
            break
    assert not live.any()
    return [ok.tolist(), lengths.tolist(), first]


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = {}
    for seed in (101, 202, 303):
        delta = (
            np.random.default_rng(seed + 109000)
            .uniform(-0.36, 0.36, 128)
            .astype(np.float32)
        )
        data[seed] = [
            delta.tolist(),
            *[replay(seed, "cpu", delta, b) for b in (128, 8, 1)],
        ]
    (D / f"batch_{sys.argv[1]}.json").write_text(json.dumps(data, allow_nan=False))
