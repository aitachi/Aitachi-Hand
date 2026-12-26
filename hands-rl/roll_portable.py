"""Replay PPO feedback on both platforms using the same exported actor."""

import platform
import sys
from multiprocessing import Pool

import numpy as np

from roll_diag import OUT, Engine, save


def export():
    from stable_baselines3 import PPO

    for seed in (11, 22, 33):
        model = PPO.load(OUT / f"ppo_{seed}.zip", device="cpu")
        layers = [*model.policy.mlp_extractor.policy_net, model.policy.action_net]
        np.savez(
            OUT / f"actor_{seed}.npz",
            *[v.detach().numpy() for layer in layers for v in layer.parameters()],
        )
        act = policy(seed)
        for obs in (
            np.random.default_rng(0).uniform(-3, 3, (100, 10)).astype(np.float32)
        ):
            np.testing.assert_allclose(
                act(obs), model.predict(obs, deterministic=True)[0], atol=1e-6
            )


def policy(seed):
    with np.load(OUT / f"actor_{seed}.npz") as f:
        a, b, c, d, e, h = f.values()

    def predict(x):
        return np.clip(e @ np.tanh(c @ np.tanh(a @ x + b) + d) + h, -1, 1)

    return predict


def test(seed):
    act = policy(seed)
    e = Engine()
    rows = []
    for i in range(190000, 190048):
        obs = e.reset(i, error=0.00018)
        for _ in range(20):
            obs, _, done = e.step(act(obs))
            if done:
                break
        rows.append(dict(sample=i, **e.result))
    save(f"{platform.system()}_actor_{seed}", rows)


if __name__ == "__main__":
    if "export" in sys.argv:
        export()
    with Pool(3) as pool:
        pool.map(test, [11, 22, 33])
