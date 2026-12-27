from multiprocessing import Pool

import gymnasium as gym
import numpy as np

from cg import TRAIN, write
from cg_core import actor
from nx_control import OUT, Trial, engine, ref


class Env(gym.Env):
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    observation_space = gym.spaces.Box(-3.0, 3.0, (16,), np.float32)

    def __init__(self):
        self.t = Trial()
        self.rows = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        self.case = (
            int(r.choice(TRAIN)),
            int(r.integers(5)),
            int(r.integers(12000000, 18000000)),
            int(r.choice([0, 20, 60, 100])),
        )
        return self.t.reset(*self.case), {}

    def step(self, a):
        o, r, done = self.t.step(a)
        if done:
            self.rows.append(
                [*self.case, self.t.e.result["ok"], self.t.e.result["spin"]]
            )
        return o, r, done, False, {}


def train(seed):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    env = Env()
    m = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        device="cuda",
        n_steps=256,
        batch_size=64,
        n_epochs=8,
        gamma=0.96,
        learning_rate=0.0007,
        policy_kwargs={"net_arch": [64, 64], "log_std_init": -1.2},
    )
    assert m.device.type == "cuda"
    m.learn(4096)
    layers = [*m.policy.mlp_extractor.policy_net, m.policy.action_net]
    f = OUT / f"pi_{seed}.npz"
    np.savez(f, *[v.detach().cpu().numpy() for l in layers for v in l.parameters()])
    pi = actor(f)
    for x in np.random.default_rng(10).uniform(-2, 2, (40, 16)).astype("f"):
        np.testing.assert_allclose(
            pi(x), m.predict(x, deterministic=True)[0], atol=1e-5
        )
    write(
        OUT / f"log_{seed}.json",
        {
            "device": torch.cuda.get_device_name(),
            "steps": m.num_timesteps,
            "episodes": env.rows,
        },
    )
    print(seed, len(env.rows), flush=True)


if __name__ == "__main__":
    for d in TRAIN:
        engine(d)
        for j in range(5):
            ref(d, j, "cal")
    with Pool(5) as pool:
        pool.map(train, [11, 22, 33, 44, 55])
