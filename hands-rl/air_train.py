"""Residual policies. One decision per gait period; no policy directly moves the cap."""

import json
import sys

import gymnasium as gym
import numpy as np

from air_turn import OUT, Engine


class Gait(gym.Env):
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    observation_space = gym.spaces.Box(-3.0, 3.0, (10,), np.float32)

    def __init__(self):
        self.engine = Engine()
        self.scale = 1.0
        self.results = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self.engine.reset(int(self.np_random.integers(1, 10000000))), {}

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
                for _ in range(16):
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
    elif name in ("sac", "sacsmall"):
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
    model.learn(2048)
    model.save(path)
    return lambda s: model.predict(s, deterministic=True)[0] * env.scale


def run(name, seed):
    env = Gait()
    if name == "sacsmall":
        env.scale = 0.35
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{name}_{seed}"
    policy = fit(env, name, seed, path) if name != "base" else lambda s: np.zeros(3)
    path.with_suffix(".train").write_text(json.dumps(env.results))
    e = env.engine
    for label, jitter, n in [("main", 0.00045, 100), ("wide", 0.0015, 32)]:
        records = []
        for i in range(n):
            sample = (170000 if label == "main" else 180000) + i
            obs = e.reset(sample, jitter)
            actions = []
            for _ in range(16):
                act = policy(obs)
                actions.append(act.tolist())
                obs, _r, done = e.step(act)
                if done:
                    break
            records.append(dict(sample=sample, **e.result))
            if i == 0 and label == "main":
                np.savez_compressed(
                    path.with_suffix(".npz"), x=e.x[: e.i], actions=actions
                )
            if i % 25 == 0:
                print(name, seed, label, i, sum(t["ok"] for t in records), flush=True)
        (OUT / f"{path.name}_{label}.json").write_text(json.dumps(records, indent=1))
        print(name, label, sum(t["ok"] for t in records), flush=True)


def restore(name, seed):
    path = OUT / f"{name}_{seed}"
    if name == "base":
        return lambda s: np.zeros(3)
    if name == "cem":
        w = np.load(path.with_suffix(".npy"))
        return lambda s: linear(w, s)
    import torch
    from stable_baselines3 import PPO, SAC

    torch.set_num_threads(1)
    agent = {"ppo": PPO, "sac": SAC, "sacsmall": SAC}[name].load(
        str(path), device="cpu"
    )
    return lambda s: (
        agent.predict(s, deterministic=True)[0] * (0.35 if name == "sacsmall" else 1.0)
    )


def stress(name, seed):
    policy = restore(name, seed)
    e = Engine()
    for label, error, mass in [("sensor", 0.00018, 1.0), ("heavy", 0.0, 1.4)]:
        e.m.body_mass[e.lid] = 0.0025 * mass
        e.m.body_inertia[e.lid] *= mass
        import mujoco as mj

        mj.mj_setConst(e.m, e.d)
        records = []
        for i in range(48):
            sample = 190000 + i
            obs = e.reset(sample, 0.00045, error)
            for _ in range(16):
                obs, _r, done = e.step(policy(obs))
                if done:
                    break
            records.append(dict(sample=sample, **e.result))
        (OUT / f"{name}_{seed}_{label}.json").write_text(json.dumps(records, indent=1))
        print(name, label, sum(t["ok"] for t in records), flush=True)


if __name__ == "__main__":
    (stress if "--stress" in sys.argv else run)(sys.argv[1], int(sys.argv[2]))
