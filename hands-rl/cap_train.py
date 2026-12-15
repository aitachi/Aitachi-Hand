"""Matched residual training. All four channels are policy outputs, never object commands."""

import os
from cap import FLAT, Cap, DIR, episode, np, json
import sys, time

SCREW = "--screw" in sys.argv
if SCREW:
    from screw import Screw, DIR


def train(method, seed):
    import torch

    torch.set_num_threads(1)
    t = Screw() if SCREW else Cap()
    rng = np.random.default_rng(seed)
    path = DIR / f"{method}_{seed}"
    start = time.monotonic()
    if method == "cem":
        mean = np.zeros(4)
        sd = np.full(4, 0.6)
        log = []
        for gen in range(8):
            candidates = np.clip(rng.normal(mean, sd, (16, 4)), -1, 1)
            scores = []
            for a in candidates:
                episode(t, int(rng.integers(100000, 200000)), lambda _: a)
                scores.append(t.total)
            top = candidates[np.argsort(scores)[-4:]]
            mean = 0.25 * mean + 0.75 * top.mean(0)
            sd = np.maximum(0.07, 0.3 * sd + 0.7 * top.std(0))
            log.append([gen, mean.tolist(), np.mean(scores)])
        path.with_suffix(".json").write_text(
            json.dumps(dict(vector=mean.tolist(), history=log))
        )
    else:
        from stable_baselines3 import PPO, SAC

        cls, kw = (
            (
                PPO,
                dict(
                    n_steps=96,
                    batch_size=32,
                    n_epochs=6,
                    policy_kwargs=dict(net_arch=[32, 32], log_std_init=-1.0),
                ),
            )
            if method == "ppo"
            else (
                SAC,
                dict(
                    learning_starts=96,
                    batch_size=32,
                    buffer_size=1024,
                    policy_kwargs=dict(net_arch=[32, 32]),
                ),
            )
        )
        model = cls("MlpPolicy", t, device="cpu", seed=seed, learning_rate=0.0006, **kw)
        model.learn(total_timesteps=768)
        model.save(path)
    assert t.frames == 19200 and t.episodes == 128
    path.with_suffix(".train").write_text(
        json.dumps(
            dict(
                episodes=t.episodes,
                frames=t.frames,
                success=t.wins,
                seconds=time.monotonic() - start,
            )
        )
    )


def actor(method, seed):
    path = DIR / f"{method}_{seed}"
    if method == "cem":
        vector = np.array(json.loads(path.with_suffix(".json").read_text())["vector"])
        return lambda _: vector
    if seed == 0:
        return lambda _: np.zeros(4)
    import torch

    torch.set_num_threads(1)
    from stable_baselines3 import PPO, SAC

    model = (PPO if method == "ppo" else SAC).load(
        path.with_suffix(".zip"), device="cpu"
    )
    return lambda obs: model.predict(obs, deterministic=True)[0]


def test(method, seed):
    act = actor(method, seed)
    task = (
        Screw()
        if SCREW
        else Cap(align=method != "blind", feedback=method != "openloop")
    )
    tuned = not SCREW and FLAT and os.getenv("CAP_TUNE", "1") == "1"
    out = DIR / "tuned" if tuned else DIR
    out.mkdir(exist_ok=True)
    for noise in (1, 2, 3):
        task.noise = noise
        rows = [
            episode(task, i, act)
            for i in (
                range(67000, 67100)
                if SCREW
                else range(65000, 65100)
                if tuned
                else range(63000, 63100)
                if FLAT
                else range(61000, 61100)
            )
        ]
        (out / f"{method}_{seed}_{noise}.eval").write_text(json.dumps(rows))
        print(method, seed, noise, sum(r["ok"] for r in rows), flush=True)


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    method, seed = sys.argv[1], int(sys.argv[2])
    if seed and "--eval" not in sys.argv:
        train(method, seed)
    test(method, seed)
