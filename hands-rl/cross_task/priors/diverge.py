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
    fixed = D / "fixed_actions.npy"
    recorded = np.load(fixed, allow_pickle=False) if mode == "open" else None
    obs = env.observe()
    actions = []
    stack = []
    active = torch.ones(128, dtype=torch.bool)
    outcome = torch.zeros(128)
    lengths = outcome.clone()
    for t in range(60):
        if mode == "open":
            a = torch.tensor(recorded[t])
        elif mode == "single":
            a = torch.cat(
                [model.policy_net(x).chunk(2, -1)[0].tanh() for x in obs.split(1)]
            )
        else:
            a = model.policy_net(obs).chunk(2, -1)[0].tanh()
        actions.append(a.numpy().copy())
        stack.append([obs[-1].tolist(), a[-1].tolist()])
        obs, _, done, info = env.step(a)
        lengths += active
        outcome = torch.where(active & done, info["episode_success"].float(), outcome)
        active &= ~done
    if mode == "save":
        np.save(fixed, np.stack(actions))
    return [stack, outcome.tolist(), lengths.tolist(), active.tolist()]


if __name__ == "__main__":
    shift = np.random.default_rng(105202).choice([-1, 1], 128).astype(np.float32) * 0.3
    name = sys.argv[1]
    modes = ["save" if name == "linux" else "batch", "open", "single"]
    r = [replay(202, "cpu", shift, m) for m in modes]
    (D / f"diverge_{name}.json").write_text(json.dumps(r, allow_nan=False))
    print([(v[1][-1], v[2][-1]) for v in r])
