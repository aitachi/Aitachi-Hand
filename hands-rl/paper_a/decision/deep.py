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
seed = 62100 + int(num)
name = f"{task}_{alg}_{seed}"
envname = dict(pendulum="Pendulum-v1", hopper="Hopper-v5", ant="Ant-v5")[task]


def make():
    env = gym.make(envname)
    # Legacy reproduces the missing episode-info log. Default enables episode logging.
    return Monitor(env)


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


class Project:
    calls = 0

    def __getattr__(self, k):
        return getattr(torch.nn.functional, k)

    def capture(self, module, args):
        self.x = args[0].detach()

    def mse_loss(self, a, b):
        e = (a - b).reshape(-1, 1)
        self.calls += 1
        with torch.no_grad():
            x = self.x
            assert x.shape[0] == len(e)
            x = (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-4)
            x = torch.cat([torch.ones_like(x[:, :1]), x], 1)
            p = x @ torch.linalg.solve(
                x.T @ x + 0.05 * len(x) * torch.eye(x.shape[1]), x.T @ e.detach()
            )
        return (e.square() - 0.65 * (2 * e - e.detach()) * p).mean()


arm = sys.argv[4]
assert arm in ["plain", "project"]
adapter = Project()
if arm == "project":
    (
        model.policy.mlp_extractor if alg == "ppo" else model.critic
    ).register_forward_pre_hook(adapter.capture)
    sys.modules[type(model).__module__].F = adapter
name = arm + "_" + name
model.learn(600000, callback=Log())
elapsed = time.time() - start
assert bool(adapter.calls) == (arm == "project") and model.num_timesteps >= 600000
v.training = False
v.norm_reward = False
v.seed(700000 + seed)
obs = v.reset()
ret = np.zeros(16)
scores = [[] for _ in range(16)]
while min(map(len, scores)) < 2:
    act, _ = model.predict(obs, deterministic=True)
    obs, r, done, _ = v.step(act)
    ret += r
    for j in np.where(done)[0]:
        scores[j].append(ret[j])
        ret[j] = 0
scores = np.array([a[:2] for a in scores])
assert np.isfinite(scores).all() and np.isfinite(trace).all()
policy = model.policy if alg == "ppo" else model.actor
np.savez_compressed(
    name + ".npz",
    trace=trace,
    returns=scores,
    seconds=elapsed,
    updates=model._n_updates,
    calls=adapter.calls,
    steps=model.num_timesteps,
    mean=v.obs_rms.mean,
    var=v.obs_rms.var,
    **{k: z.detach().cpu().numpy() for k, z in policy.state_dict().items()},
)
print("DONE", name, scores.mean(), flush=True)
