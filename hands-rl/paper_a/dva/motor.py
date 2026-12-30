"""Full collection budgets. Launch one fit per CLI process."""

import os, sys, time, json
from pathlib import Path
import gymnasium as gym, numpy as np, torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3 import PPO, TD3, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback

torch.set_num_threads(1)
task, alg, num = sys.argv[1:4]
seed = 38100 + int(num)
name = f"{task}_{alg}_{seed}"
envname = dict(walker="Walker2d-v5", hopper="Hopper-v5", ant="Ant-v5")[task]


def make():
    env = gym.make(envname)
    # Legacy reproduces the missing episode-info log. Default enables episode logging.
    return env if os.getenv("A158_LEGACY_LOG") else Monitor(env)


start = time.time()
v = VecNormalize(DummyVecEnv([make for _ in range(16)]), norm_reward=alg == "ppo")


class Log(BaseCallback):
    def _on_step(self):
        if self.n_calls % 2048 == 0:
            print(name, self.num_timesteps, round(time.time() - start, 1), flush=True)
            trace.append(
                [
                    self.num_timesteps,
                    np.mean([x["r"] for x in self.model.ep_info_buffer])
                    if self.model.ep_info_buffer
                    else np.nan,
                    time.time() - start,
                ]
            )
        return True


trace = []
kw = dict(
    policy="MlpPolicy",
    env=v,
    seed=seed,
    device="cpu",
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=0,
)
if alg == "ppo":
    model = PPO(**kw, n_steps=128, batch_size=512, n_epochs=6, target_kl=0.03)
else:
    if alg == "td3":
        kw["action_noise"] = NormalActionNoise(
            np.zeros(v.action_space.shape), np.full(v.action_space.shape, 0.1)
        )
    model = dict(td3=TD3, sac=SAC)[alg](
        **kw,
        learning_starts=4096,
        buffer_size=300000,
        train_freq=1,
        gradient_steps=1,
        batch_size=256,
        learning_rate=0.0003,
    )


# Restrict the loss adapter to the selected SB3 algorithm module.
class DVAFunctional:
    def __init__(self):
        self.calls = 0

    def __getattr__(self, k):
        return getattr(torch.nn.functional, k)

    def mse_loss(self, a, b):
        error = a - b
        with torch.no_grad():
            z = error.abs()
            z = z / z.mean().clamp_min(1e-6)
            w = 1 + 0.35 * z * (1 - z).exp()
            w = w / w.mean()
        self.calls += 1
        return (w * error.square()).mean()


adapter = DVAFunctional()
if "--plain" not in sys.argv:
    sys.modules[type(model).__module__].F = adapter
held = "--held" in sys.argv
if "--replicate" in sys.argv:
    name = ("plain_" if "--plain" in sys.argv else "weighted_") + name
if held:
    params = np.load(name + "_weights.npz")
    v.obs_rms.mean = params["mean"]
    v.obs_rms.var = params["var"]
    v.training = False
    v.norm_reward = False
    policy = model.policy if alg == "ppo" else model.actor
    policy.load_state_dict(
        {
            k: torch.from_numpy(params[k])
            for k in params.files
            if k not in ("mean", "var")
        }
    )
    elapsed = 0
    name = "fresh_" + name
else:
    model.learn(600000, callback=Log())
    assert adapter.calls or "--plain" in sys.argv
    elapsed = time.time() - start
    assert model.num_timesteps >= 600000
    v.training = False
    v.norm_reward = False
    policy = model.policy if alg == "ppo" else model.actor
    np.savez_compressed(
        name + "_weights.npz",
        mean=v.obs_rms.mean,
        var=v.obs_rms.var,
        **{
            k: x.detach().numpy()
            for k, x in policy.state_dict().items()
            if "critic" not in k
        },
    )


# Vectorised deterministic evaluation. No auto-reset rewards after the first episode.
def test(q):
    base = (978000 if held else 701000) + int(num) * 100
    g = np.random.default_rng(base)
    n = 64
    p = g.uniform(0.15, 0.85, n)
    b = g.uniform(-0.35, 0.35, n)
    after = np.where(g.random(n) < p, -b, b)
    pilot = b + 0.18 * g.normal(size=n)
    delay = np.arange(n) % 2 * 8
    e = DummyVecEnv([make for _ in range(n)])
    e.seed(base)
    obs = e.reset()
    live = np.ones(n, bool)
    ret = np.zeros(n)
    length = np.zeros(n)
    first = np.linalg.norm(v.normalize_obs(obs), axis=1)
    late = np.zeros(n)
    for step in range(1000):
        norm = v.normalize_obs(obs)
        if step == 16:
            late = np.linalg.norm(norm, axis=1)
        act = model.predict(norm, deterministic=True)[0]
        if q >= 0:
            estimate = np.where(
                (q % 2 == 1) & (step >= 16 + delay),
                after,
                np.where((q >= 2) & (step >= delay), b, pilot),
            )
            act[:, 0] = np.clip(
                act[:, 0] + (b if step < 8 else after) - estimate, -1, 1
            )
        obs, r, done, _ = e.step(act)
        ret += live * r
        length += live
        live &= ~done
        if not live.any():
            break
    e.close()
    return np.stack([ret, length, p, delay, pilot, first, late], 1)


if "--replicate" in sys.argv:
    clean = test(-1)
    assert np.isfinite(clean).all() and np.isfinite(trace).all()
    np.savez_compressed(
        name + ".npz",
        cases=clean,
        trace=trace,
        steps=model.num_timesteps,
        seconds=elapsed,
        updates=model._n_updates,
        loss_calls=adapter.calls,
    )
    print("COMPLETE", name, clean[:, 0].mean(), flush=True)
    sys.exit()
a = np.stack([test(q) for q in [-1, 0, 1, 2, 3]], 1)
assert np.isfinite(a).all()
if held:
    np.savez_compressed(name + ".npz", cases=a)
else:
    np.savez_compressed(
        name + ".npz",
        cases=a,
        trace=trace,
        steps=model.num_timesteps,
        seconds=elapsed,
        updates=model._n_updates,
        loss_calls=adapter.calls,
    )
print("DONE", name, model.num_timesteps, a[:, :, 0].mean(0), flush=True)

if not held:
    held = True
    fresh = np.stack([test(q) for q in [-1, 0, 1, 2, 3]], 1)
    assert np.isfinite(fresh).all()
    np.savez_compressed("fresh_" + name + ".npz", cases=fresh)
    print("COMPLETE", name, adapter.calls, flush=True)
