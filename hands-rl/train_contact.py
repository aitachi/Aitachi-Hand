"""Matched 4096 cycle decisions per optimizer, deterministic policy selection on dev only."""

import json, sys, time
import numpy as np
from strict_four import BASE, OUT, Task, rollout

from strict_four import OUT as FIRST

FINAL = "--final" in sys.argv
if FINAL:
    OUT = FIRST / "final"
    OUT.mkdir(exist_ok=True)


def build(method="prior", record=False):
    task = Task(BASE if method == "old" else prior(), record=record)
    if FINAL and method not in ("old", "unbraked"):
        task.brakes = json.loads((FIRST / "brakes.json").read_text())["brakes"]
    return task


def prior():
    return np.array(json.loads((FIRST / "prior.json").read_text())["params"])


def actor(method, path):
    if method == "cem":
        vector = np.array(json.loads(path.with_suffix(".json").read_text()))
        return lambda _: vector
    from stable_baselines3 import PPO, SAC

    model = (PPO if method == "ppo" else SAC).load(
        path.with_suffix(".zip"), device="cpu"
    )
    return lambda obs: model.predict(obs, deterministic=True)[0]


def evaluate(task, act, seeds):
    return [rollout(task, i, act) for i in seeds]


def train(method, seed):
    import torch

    torch.set_num_threads(1)
    start = time.monotonic()
    task = build()
    tag = f"{method}_{seed}"
    rng = np.random.default_rng(seed)
    if method == "cem":
        mean = np.zeros(6)
        scale = np.full(6, 0.45)
        task.reset(seed=seed)
    else:
        from stable_baselines3 import PPO, SAC

        cls, kwargs = (
            (
                PPO,
                dict(
                    n_steps=128,
                    n_epochs=6,
                    policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.6),
                ),
            )
            if method == "ppo"
            else (
                SAC,
                dict(
                    buffer_size=8192,
                    learning_starts=128,
                    gradient_steps=1,
                    ent_coef="auto_0.08",
                    policy_kwargs=dict(net_arch=[64, 64]),
                ),
            )
        )
        model = cls(
            "MlpPolicy",
            task,
            device="cpu",
            seed=seed,
            batch_size=64,
            gamma=0.98,
            learning_rate=0.0005,
            **kwargs,
        )
    history = []
    for stage in range(1, 5):
        path = OUT / f"{tag}_{stage}"
        if method == "cem":
            used = 0
            while used < 1024:
                pop = np.clip(mean + rng.normal(size=(12, 6)) * scale, -1, 1)
                pop[0] = mean
                scores = []
                for p in pop:
                    task.reset()
                    while used < 1024:
                        _, _, done, tr, _ = task.step(p)
                        used += 1
                        if done or tr:
                            scores.append(task.total)
                            break
                    if used >= 1024:
                        break
                if len(scores) == 12:
                    elite = pop[np.argsort(scores)[-4:]]
                    mean = 0.3 * mean + 0.7 * elite.mean(0)
                    scale = np.maximum(0.06, 0.3 * scale + 0.7 * elite.std(0))
            path.with_suffix(".json").write_text(json.dumps(mean.tolist()))
        else:
            model.learn(total_timesteps=1024, reset_num_timesteps=stage == 1)
            model.save(path)
            assert model.num_timesteps == stage * 1024
        history.append(
            dict(
                decisions=1024 * stage,
                frames=task.frames,
                episodes=task.episodes,
                wins=task.wins,
                seconds=round(time.monotonic() - start, 2),
            )
        )
        print(tag, history[-1], flush=True)
    dev = build()
    for i, h in enumerate(history, 1):
        a = actor(method, OUT / f"{tag}_{i}")
        rows = evaluate(dev, a, range(7800, 7816) if FINAL else range(7500, 7516))
        h["dev"] = sum(r["ok"] for r in rows)
        h["progress"] = round(sum(r["deg"] for r in rows), 4)
    stage = max(range(4), key=lambda j: (history[j]["dev"], history[j]["progress"])) + 1
    (OUT / f"{tag}.train").write_text(
        json.dumps(dict(stage=stage, history=history), indent=1)
    )
    print(tag, stage, "selected", flush=True)


def policy(method, seed):
    tag = f"{method}_{seed}"
    stage = json.loads((OUT / f"{tag}.train").read_text())["stage"]
    return actor(method, OUT / f"{tag}_{stage}")


def test(method, seed):
    if method in ("ppo", "sac"):
        import torch

        torch.set_num_threads(1)
    act = policy(method, seed) if seed else lambda _: np.zeros(6)
    task = build(method)
    rows = evaluate(task, act, range(44000, 44100) if FINAL else range(43000, 43100))
    (OUT / f"{method}_{seed}.eval").write_text(json.dumps(rows))
    print(method, seed, sum(r["ok"] for r in rows), flush=True)


if __name__ == "__main__":
    method, seed = sys.argv[1], int(sys.argv[2])
    if seed and "--eval" not in sys.argv:
        train(method, seed)
    test(method, seed)
