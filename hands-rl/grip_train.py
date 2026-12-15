"""Matched-budget residual stroke optimization. Requires the V2 environment and SB3."""

import argparse
import os
import json
import time
from pathlib import Path
import numpy as np
import gymnasium as gym
from high_grip import AitachiCoinV2, wave, action

OUT = Path(__file__).resolve().parent / "grip"
FAST = os.getenv("GRIP_FAST") == "1"
if FAST:
    OUT = OUT / "strict"
BUDGET = 4096
SEEDS = (11, 22, 33)


class Grip(gym.Env):
    def __init__(self, horizon=300, mu=1.2, jitter=1.0):
        self.env = AitachiCoinV2(palm_mu=mu, jitter=jitter)
        self.env.max_steps = horizon
        self.base = np.array(json.loads((OUT / "prior.json").read_text()))
        self.period = len(self.base) if FAST else round(self.base[13])
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (10,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)
        self.frames = 0

    def obs(self):
        e = self.env
        _, _, location = e._pose()
        return np.clip(
            np.array(
                [
                    *(location - e.start) * 100,
                    *(location[:2] * 100),
                    -e.spin_acc / 6.283,
                    self.last,
                    e.touch,
                    e.supported,
                    e.brake_at is not None,
                ],
                dtype=np.float32,
            ),
            -10.0,
            10.0,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        seed = int(self.np_random.integers(10**6, 2 * 10**6)) if seed is None else seed
        self.env.reset(seed=seed)
        self.last = self.drift = self.peak = self.air = self.total = 0
        self.before = None
        self.prev = np.zeros(6)
        self.cycle = self.base.copy() if FAST else wave(self.base)
        return self.obs(), {}

    def set_cycle(self, residual):
        e = self.env
        p = self.base.copy()
        # Adapt lateral endpoints, common pressure, differential pressure and release.
        x, y, z, w, lift, delay = np.clip(residual, -1, 1)
        if FAST:
            sign = np.sin(np.arange(len(p)) * 2 * np.pi / len(p))
            p[:, 0] += 0.030 * x
            p[:, 3] += 0.030 * y
            p[:, 2] += 0.006 * z + 0.006 * w + 0.009 * lift * sign
            p[:, 5] += 0.006 * z - 0.006 * w + 0.009 * delay * sign
            if e.brake_at is None:
                self.cycle = p
        else:
            p[[0, 6]] += x * 0.045
            p[[3, 9]] += y * 0.045
            p[[2, 8]] += 0.012 * z + 0.009 * w
            p[[5, 11]] += 0.012 * z - 0.009 * w
            p[12] += 0.024 * lift
            p[15] += 0.035 * delay
            if e.brake_at is None:
                self.cycle = wave(p)

    def step(self, residual):
        self.set_cycle(residual)
        e = self.env
        start = e.spin_acc
        back = air = 0
        for _ in range(self.period):
            old = e.spin_acc
            _, _, done, tr, info = e.step(action(e, self.cycle))
            self.frames += 1
            self.peak = max(self.peak, info["max_penetration_mm"])
            self.drift = max(self.drift, info["drift_mm"])
            back += max(0, e.spin_acc - old)
            air += int(not info["supported"])
            if e.step_count == 150:
                self.before = -info["spin_deg"]
            if done or tr:
                break
        self.air += air
        self.last = start - e.spin_acc
        success = bool(info["is_success"])
        # Preserve reverse motion, penalize slip, loss of support and abrupt residuals.
        r = (
            4 * self.last
            - 2 * back
            - 0.04 * air
            - 0.01 * info["drift_mm"]
            - 0.1 * info["max_penetration_mm"]
        )
        r -= 0.01 * np.mean((residual - self.prev) ** 2)
        r += success * (
            8 + (300 - e.step_count) / 30 + 5 * (e.step_count <= 150)
        ) - 8 * (done and not success)
        if FAST:
            # Dense time advantage above the pace needed for 360 degrees.
            r += (
                2 * self.last
                - 0.10 * int(back > 0.03)
                + 8 * int(success and e.step_count <= 150)
            )
        self.prev = residual.copy()
        self.total += r
        return self.obs(), float(r), done, tr, info


def train(method, seed):
    import torch

    torch.set_num_threads(1)
    from stable_baselines3 import PPO, SAC

    env = Grip(horizon=150 if FAST else 300)
    base = OUT / f"{method}_{seed}"
    start = time.monotonic()
    if method == "cem":
        rng = np.random.default_rng(seed)
        avg = np.zeros(6)
        sd = np.ones(6) * 0.6
        used = 0
        logs = []
        env.reset(seed=seed)
        while used < BUDGET:
            candidates = np.clip(avg + sd * rng.normal(size=(12, 6)), -1, 1)
            candidates[0] = avg
            rewards = []
            for a in candidates:
                env.reset()
                while used < BUDGET:
                    _, _, done, tr, _ = env.step(a)
                    used += 1
                    if done or tr:
                        rewards.append(float(env.total))
                        break
                if used >= BUDGET:
                    break
            if len(rewards) == 12:
                elite = candidates[np.argsort(rewards)[-4:]]
                avg = 0.2 * avg + 0.8 * elite.mean(axis=0)
                sd = np.maximum(0.08, 0.25 * sd + 0.75 * elite.std(axis=0))
                logs.append([used, max(rewards), avg.tolist()])
        base.with_suffix(".json").write_text(
            json.dumps(dict(params=avg.tolist(), trace=logs))
        )
    else:
        cls, kw = (
            (
                PPO,
                dict(
                    n_steps=128,
                    n_epochs=6,
                    ent_coef=0.001,
                    policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.4),
                ),
            )
            if method == "ppo"
            else (
                SAC,
                dict(
                    buffer_size=10000,
                    learning_starts=128,
                    gradient_steps=1,
                    policy_kwargs=dict(net_arch=[64, 64]),
                    ent_coef="auto_0.05",
                ),
            )
        )
        model = cls(
            "MlpPolicy",
            env,
            device="cpu",
            seed=seed,
            batch_size=64,
            learning_rate=0.0006,
            gamma=0.98,
            **kw,
        )
        model.learn(total_timesteps=BUDGET)
        model.save(str(base))
    elapsed = time.monotonic() - start
    base.with_suffix(".train").write_text(
        json.dumps(
            dict(
                method=method,
                seed=seed,
                decisions=BUDGET,
                frames=env.frames,
                seconds=elapsed,
            )
        )
    )
    print(method, seed, env.frames, elapsed, flush=True)


def policy(method, seed):
    base = OUT / f"{method}_{seed}"
    if method == "cem":
        params = np.array(json.loads(base.with_suffix(".json").read_text())["params"])
        return lambda obs: params
    if method == "prior":
        return lambda obs: np.zeros(6)
    import torch

    torch.set_num_threads(1)
    from stable_baselines3 import PPO, SAC

    model = (PPO if method == "ppo" else SAC).load(str(base), device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]


def evaluate(method, seed, n=100):
    act = policy(method, seed)
    env = Grip()
    results = []
    offset = 30000 if FAST else 20000
    for k in range(offset, offset + n):
        obs, _ = env.reset(seed=k)
        while True:
            obs, _, done, tr, info = env.step(act(obs))
            if done or tr:
                break
        e = env.env
        ok = bool(info["is_success"])
        if ok:
            assert (
                e.still >= 5
                and -e.spin_acc >= 2 * np.pi
                and e.touches >= 5
                and env.peak <= 2
                and e.supported
            )
        results.append(
            dict(
                seed=k,
                success=ok,
                strict=ok and e.step_count <= 150,
                steps=e.step_count,
                deg=-float(info["spin_deg"]),
                deg3=env.before,
                drop=bool(info["drop"]),
                failed=bool(done and not ok),
                peak=float(env.peak),
                drift=float(env.drift),
                still=e.still,
                air=env.air,
                contacts=e.touches,
            )
        )
    (OUT / f"{method}_{seed}.eval").write_text(json.dumps(results, indent=1))
    print(
        method,
        seed,
        sum(r["strict"] for r in results),
        sum(r["success"] for r in results),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("prior", "ppo", "sac", "cem"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()
    if not args.eval and args.method != "prior":
        train(args.method, args.seed)
    evaluate(args.method, args.seed)
