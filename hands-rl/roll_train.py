"""Residual policies. One decision per gait period; no policy directly moves the cap."""

import json
import sys

import gymnasium as gym
import numpy as np

from bare_train import fit
from roll import OUT, Engine


class Gait(gym.Env):
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    observation_space = gym.spaces.Box(-3.0, 3.0, (10,), np.float32)

    def __init__(self):
        self.engine = Engine()
        self.scale = 1.0
        self.results = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self.engine.reset(
            int(self.np_random.integers(1000000, 10000000)), error=0.00018
        ), {}

    def step(self, action):
        obs, r, done = self.engine.step(action * self.scale)
        if done:
            self.results.append(self.engine.result)
        return obs, r, done, False, {}


GROUPS = {
    "sensor": (190000, 48, 0.00045, 0.00018),
    "blind": (330000, 100, 0.00045, 0.00018),
    "main": (170000, 100, 0.00045, 0.0),
    "wide": (180000, 32, 0.0015, 0.0),
    "heavy": (190000, 48, 0.00045, 0.0),
}


def evaluate(e, policy, tag):
    import mujoco as mj

    for label, (start, n, jitter, error) in GROUPS.items():
        if label == "heavy":
            e.m.body_mass[e.lid] *= 1.4
            e.m.body_inertia[e.lid] *= 1.4
            mj.mj_setConst(e.m, e.d)
        rows = []
        for sample in range(start, start + n):
            obs = e.reset(sample, jitter, error)
            acts = []
            for _ in range(20):
                act = policy(obs)
                acts.append(act)
                obs, _, done = e.step(act)
                if done:
                    break
            rows.append(
                dict(
                    sample=sample,
                    actions=np.asarray(acts).tolist() if label == "sensor" else None,
                    **e.result,
                )
            )
            if sample == start and label in ("blind", "sensor"):
                np.savez_compressed(
                    OUT / f"{tag}_{label}.npz", x=e.x[: e.i], actions=acts
                )
        (OUT / f"{tag}_{label}.json").write_text(json.dumps(rows, indent=1))
        print(tag, label, sum(r["ok"] for r in rows), flush=True)


def run(name, seed):
    env = Gait()
    OUT.mkdir(exist_ok=True)
    tag = f"{name}_{seed}"
    if name in ("fixed", "base"):
        policy = lambda s: np.zeros(3)
        if name == "fixed":
            e = env.engine
            e.reset(0)
            for _ in range(20):
                e.step(np.zeros(3))
            e.fixed = e.command.copy()
    else:
        policy = fit(env, name, seed, OUT / tag)
        (OUT / f"{tag}.train").write_text(json.dumps(env.results))
    evaluate(env.engine, policy, tag)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
