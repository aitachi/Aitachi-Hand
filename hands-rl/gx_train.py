"""Equal decision budgets. Fixed actor snapshots evaluated with paired controller toggles."""

import time
from multiprocessing import Pool

import gymnasium as gym
import numpy as np

from cg import write
from gx import OUT, SEEDS, TRAIN, PolicyTrial, actor, prepare

N = 2048


class Env(gym.Env):
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    observation_space = gym.spaces.Box(-3.0, 3.0, (16,), np.float32)

    def __init__(self, random):
        self.random = random
        self.n = 0
        self.rows = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        stage = min(3, self.n * 4 // N)
        if self.random:
            stage = int(r.integers(4))
        shapes = [TRAIN[:4], TRAIN[1:5], TRAIN[2:6], TRAIN][stage]
        self.case = (
            int(r.choice([26, 28, 30])),
            int(r.integers(5)),
            int(r.integers(40000000, 49000000)),
            int(r.choice([0, 20, 60, 100])),
            "cal",
            "predict",
            str(r.choice(shapes)),
        )
        self.t = PolicyTrial("0")
        self.t.loss = 0.0
        return self.t.reset(*self.case), {}

    def step(self, a):
        o, r, done = self.t.step(a)
        self.n += 1
        if done:
            self.rows.append(
                [self.n, *self.case, self.t.e.result["ok"], self.t.e.result["spin"]]
            )
        return o, r, done, False, {}


def train(job):
    import torch
    from sb3_contrib import TRPO
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.noise import NormalActionNoise

    alg, seed = job
    name = f"{alg}_{seed}"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    env = Env(alg == "mixed")
    common = {
        "seed": seed,
        "device": "cuda",
        "batch_size": 64,
        "gamma": 0.96,
        "learning_rate": 0.0005,
    }
    network = {"net_arch": [64, 64]}
    if alg in ("sac", "td3"):
        if alg == "td3":
            common["action_noise"] = NormalActionNoise(np.zeros(3), np.full(3, 0.2))
        model = (SAC if alg == "sac" else TD3)(
            "MlpPolicy",
            env,
            buffer_size=5000,
            learning_starts=128,
            train_freq=4,
            gradient_steps=1,
            policy_kwargs=network,
            **common,
        )
    else:
        if alg != "trpo":
            common["n_epochs"] = 8
        network["log_std_init"] = -1.2
        model = (TRPO if alg == "trpo" else PPO)(
            "MlpPolicy", env, n_steps=256, policy_kwargs=network, **common
        )
    start = time.monotonic()
    model.learn(N)
    elapsed = time.monotonic() - start
    assert model.device.type == "cuda" and env.n == N
    if alg == "sac":
        layers = [model.actor.latent_pi, model.actor.mu]
    elif alg == "td3":
        layers = [model.actor.mu]
    else:
        layers = [model.policy.mlp_extractor.policy_net, model.policy.action_net]
    np.savez(
        OUT / f"{name}.npz",
        *[p.detach().cpu().numpy() for l in layers for p in l.parameters()],
    )
    pi = actor(name)
    for x in np.random.default_rng(456).uniform(-2, 2, (50, 16)).astype("f"):
        np.testing.assert_allclose(
            pi(x), model.predict(x, deterministic=True)[0], atol=1e-5
        )
    write(
        OUT / f"{name}.json",
        {
            "seed": seed,
            "algorithm": alg,
            "seconds": elapsed,
            "device": torch.cuda.get_device_name(),
            "steps": N,
            "episodes": env.rows,
        },
    )
    print(name, len(env.rows), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    prepare([26, 28, 30], TRAIN)
    with Pool(15) as pool:
        pool.map(
            train,
            [(a, s) for s in SEEDS for a in ["ppo", "sac", "td3", "trpo", "mixed"]],
            chunksize=1,
        )
