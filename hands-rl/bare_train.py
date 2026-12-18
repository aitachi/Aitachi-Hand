"""Residual policies. One decision per gait period; no policy directly moves the cap."""

import json
import sys

import gymnasium as gym
import numpy as np

from bare import OUT, Engine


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


def linear(w, obs):
    return np.tanh(w.reshape(3, 4) @ np.r_[1, obs[1:3], obs[0]])


def fit(env, name, seed, path):
    rng = np.random.default_rng(seed)
    if name == "cem":
        env.reset(seed=seed)
        mu = np.zeros(12)
        sd = np.full(12, 0.22)
        for generation in range(8):
            candidates = rng.normal(mu, sd, (16, 12))
            scores = []
            for w in candidates:
                state, _ = env.reset()
                total = 0.0
                for _ in range(20):
                    state, r, done, _, _ = env.step(linear(w, state))
                    total += r
                    if done:
                        break
                scores.append(total)
            elite = candidates[np.argsort(scores)[-4:]]
            mu = elite.mean(0)
            sd = np.maximum(elite.std(0), 0.018)
            print(
                generation,
                np.mean(scores),
                sum(x["ok"] for x in env.results),
                flush=True,
            )
        np.save(path, mu)
        return lambda s: linear(mu, s)
    import torch
    from stable_baselines3 import PPO, SAC

    torch.set_num_threads(1)
    kw = {
        "seed": seed,
        "device": "cpu",
        "policy_kwargs": {"net_arch": [32, 32]},
        "gamma": 0.96,
    }
    if name == "ppo":
        kw["policy_kwargs"]["log_std_init"] = -1.5
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=128,
            batch_size=32,
            n_epochs=6,
            learning_rate=0.0005,
            **kw,
        )
    elif name in ("sac",):
        model = SAC(
            "MlpPolicy",
            env,
            learning_starts=96,
            batch_size=64,
            buffer_size=4096,
            ent_coef=0.05,
            learning_rate=0.0005,
            **kw,
        )
    else:
        raise ValueError(name)
    model.learn(2560)
    model.save(path)
    return lambda s: model.predict(s, deterministic=True)[0] * env.scale


GROUPS = {
    "main": (170000, 100, 0.00045, 0.0),
    "sensor": (190000, 48, 0.00045, 0.00018),
    "new": (220000, 96, 0.00045, 0.00018),
    "wide": (180000, 32, 0.0015, 0.0),
    "heavy": (190000, 48, 0.00045, 0.0),
    "roll": (190000, 48, 0.00045, 0.00018),
}


def evaluate(e, policy, tag):
    import mujoco as mj

    for label, (start, n, jitter, error) in GROUPS.items():
        if label == "heavy":
            e.m.body_mass[e.lid] *= 1.4
            e.m.body_inertia[e.lid] *= 1.4
            mj.mj_setConst(e.m, e.d)
        if label == "roll":
            e.m.body_mass[e.lid] /= 1.4
            e.m.body_inertia[e.lid] /= 1.4
            e.m.geom_friction[e.t + [e.m.geom("wall").id, e.tray], 2] = 0.002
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
            rows.append(dict(sample=sample, **e.result))
            if sample == start and label in ("main", "sensor", "new"):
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
