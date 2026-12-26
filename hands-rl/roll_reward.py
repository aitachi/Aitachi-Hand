"""Paired PPO controls. Same policy settings and training budget as roll_train."""

import json
import sys

import torch
from stable_baselines3 import PPO

import bare
from roll_train import GROUPS, OUT, Gait, fit


class NoPenalty(Gait):
    def step(self, action):
        obs, r, done = bare.Engine.step(self.engine, action)
        if done:
            self.results.append(self.engine.result)
        return obs, r, done, False, {}


def run(seed):
    env = NoPenalty()
    torch.set_num_threads(1)
    old = PPO.load(bare.OUT / f"ppo_{seed}.zip", device="cpu")
    for name in ["previous", "no_penalty"]:
        tag = f"{name}_{seed}"
        if name == "previous":

            def policy(x):
                return old.predict(x, deterministic=True)[0]
        else:
            policy = fit(env, "ppo", seed, OUT / tag)
            (OUT / f"{tag}.train").write_text(json.dumps(env.results))
        for label in ("sensor", "blind"):
            start, n, jitter, error = GROUPS[label]
            rows = []
            for sample in range(start, start + n):
                s = env.engine.reset(sample, jitter, error)
                for _ in range(20):
                    s, _, done = env.engine.step(policy(s))
                    if done:
                        break
                rows.append(dict(sample=sample, **env.engine.result))
            (OUT / f"{tag}_{label}.json").write_text(json.dumps(rows, indent=1))
            print(tag, label, sum(r["ok"] for r in rows), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
