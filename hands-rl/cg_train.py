"""Two-block PPO geometry/policy alternation. Export actors for paired controls."""

import sys

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from cg import write
from cg_core import OUT, TRAIN, Bank, actor, rank, shortlist


class Env(gym.Env):
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    observation_space = gym.spaces.Box(-3.0, 3.0, (16,), np.float32)

    def __init__(self, variant):
        self.bank = Bank()
        self.pose = shortlist()[0]
        self.variant = variant
        self.mode = "raw" if variant == "raw" else "full"
        self.log = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.case = (
            int(rng.choice(TRAIN)),
            int(rng.choice([0, 0, 1, 2])),
            int(rng.integers(1000000, 10000000)),
        )
        return self.bank.reset(self.case, self.pose), {}

    def step(self, a):
        obs, r, done, _ = self.bank.step(a, self.mode, self.variant != "reward")
        if done:
            e = self.bank.e
            self.log.append([*self.case, e.pose, e.result["ok"], e.result["spin"]])
        return obs, r, done, False, {}


def export(model, path):
    layers = [*model.policy.mlp_extractor.policy_net, model.policy.action_net]
    np.savez(path, *[v.detach().numpy() for l in layers for v in l.parameters()])
    pi = actor(path)
    for x in np.random.default_rng(0).uniform(-2, 2, (50, 16)).astype(np.float32):
        np.testing.assert_allclose(
            pi(x), model.predict(x, deterministic=True)[0], atol=1.0e-6
        )
    return pi


def train(seed, variant):
    torch.set_num_threads(1)
    env = Env(variant)
    tag = f"{variant}_{seed}"
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        device="cpu",
        gamma=0.96,
        n_steps=128,
        batch_size=32,
        n_epochs=6,
        learning_rate=0.0005,
        policy_kwargs={"net_arch": [32, 32], "log_std_init": -1.5},
    )
    model.learn(1280)
    pi = export(model, OUT / f"{tag}_mid.npz")
    provisional, scores = rank(env.bank, pi, env.mode)
    if variant != "sequential":
        env.pose = provisional
    print(tag, "update", env.pose, flush=True)
    # Force a fresh episode at the block boundary without resetting optimizer state.
    model._last_obs = None
    model.learn(1280, reset_num_timesteps=False)
    assert model.num_timesteps == 2560
    model.save(OUT / tag)
    export(model, OUT / f"{tag}.npz")
    write(
        OUT / f"{tag}.json",
        {
            "seed": seed,
            "variant": variant,
            "pose": env.pose,
            "ranking": scores,
            "episodes": env.log,
        },
    )
    print(tag, "done", flush=True)


if __name__ == "__main__":
    train(int(sys.argv[1]), sys.argv[2])
