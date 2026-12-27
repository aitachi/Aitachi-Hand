"""Matched two-stage auxiliary learners. CEM has an episode, not step, budget."""

import sys

import numpy as np
import torch
from stable_baselines3 import SAC

from cg import write
from cg_core import OUT, cases, rank
from cg_train import Env


def run(method, seed):
    torch.set_num_threads(1)
    env = Env("joint")
    rng = np.random.default_rng(seed)
    tag = f"{method}_{seed}"
    if method == "sac":
        model = SAC(
            "MlpPolicy",
            env,
            seed=seed,
            device="cpu",
            buffer_size=4096,
            batch_size=64,
            learning_starts=96,
            gamma=0.96,
            learning_rate=0.0005,
            ent_coef=0.05,
            policy_kwargs={"net_arch": [32, 32]},
        )

        def pi(x):
            return model.predict(x, deterministic=True)[0]
    else:
        env.reset(seed=seed)
        mu = np.zeros(51)
        sd = np.ones(51) * 0.08

        def pi(x):
            return np.tanh(mu.reshape(3, 17) @ np.r_[1, x])

    for stage in range(2):
        if method == "sac":
            model._last_obs = None
            model.learn(1280, reset_num_timesteps=stage == 0)
        else:
            for _ in range(4):
                samples = rng.normal(mu, sd, (16, len(mu)))
                scores = []
                for w in samples:
                    x, _ = env.reset()
                    total = 0.0
                    for _ in range(20):
                        x, r, done, _, _ = env.step(
                            np.tanh(w.reshape(3, 17) @ np.r_[1, x])
                        )
                        total += r
                        if done:
                            break
                    scores.append(total)
                elite = samples[np.argsort(scores)[-4:]]
                mu = elite.mean(0)
                sd = np.maximum(0.01, elite.std(0))
        if not stage:
            env.pose, ranking = rank(env.bank, pi, "full")
    if method == "sac":
        model.save(OUT / tag)
    else:
        np.save(OUT / tag, mu)
    write(
        OUT / f"{tag}.json", {"pose": env.pose, "ranking": ranking, "episodes": env.log}
    )
    rows = [env.bank.run(c, env.pose, pi) for c in cases("test")]
    write(OUT / f"linux_test_{tag}.json", rows)
    print(tag, sum(r["ok"] for r in rows), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
