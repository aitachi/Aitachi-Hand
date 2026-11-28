"""Generate demonstrations, fit policies, and evaluate paired MuJoCo episodes."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import mujoco
import numpy as np
from .env import Fixture, features
from .policy import ALGORITHMS, ActionChunk, PPO


def record(env, count):
    rows = []
    for seed in range(count):
        obs = env.reset(seed)
        path = []
        for _ in range(100):
            action = env.expert()
            path.append((features(obs), features(obs, True), action))
            obs, _, done, limit, _ = env.step(action)
            if done or limit:
                break
        for i, (x, blind, _) in enumerate(path):
            chunk = np.concatenate([path[min(i + j, len(path) - 1)][2] for j in range(3)])
            rows.append((x, blind, chunk))
    return tuple(np.array(field) for field in zip(*rows))


def evaluate(env, name, seed, predict, repeats, chunk=1):
    for index in range(repeats):
        for direction in (-1, 1):
            for ood in (False, True):
                eval_seed = 900_000 + index
                obs = env.reset(eval_seed, direction, ood)
                elapsed = []
                pending = []
                total = 0.
                for step in range(1, 101):
                    if not pending:
                        now = perf_counter_ns()
                        pending = list(np.asarray(predict(obs)).reshape(-1, 2)[:chunk])
                        elapsed.append((perf_counter_ns() - now) / 1e6)
                    obs, reward, done, truncated, info = env.step(pending.pop(0))
                    total += reward
                    if done or truncated:
                        break
                row = dict(method=name, train_seed=seed, eval_seed=eval_seed, task=env.task.name,
                           direction=direction, ood=int(ood), steps=step, reward=total,
                           policy_p95_ms=np.percentile(elapsed, 95), **info)
                yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("project", choices=["hand", "bimanual"])
    p.add_argument("--steps", type=int, default=8192)
    p.add_argument("--demos", type=int, default=180)
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    p.add_argument("--eval", type=int, default=24)
    p.add_argument("--output", type=Path, default=Path("results"))
    args = p.parse_args()
    if min(args.steps, args.demos, args.eval) < 1:
        p.error("steps, demos and eval must be positive")
    out = args.output / args.project
    out.mkdir(parents=True, exist_ok=True)
    env = Fixture(args.project)
    x, blind, actions = record(env, args.demos)
    np.savez_compressed(out / "sim_demonstrations.npz", x=x, without_language=blind, action_chunks=actions)
    bc, no_language = ActionChunk(), ActionChunk()
    bc.fit(x, actions)
    no_language.fit(blind, actions)
    for name, model in [("mini_vla", bc), ("no_language", no_language)]:
        np.savez(out / (name + ".npz"), **vars(model))
    rows = []
    baseline = [
        ("scripted_teacher", lambda _: env.expert(), 1),
        ("no_language", lambda o: no_language.predict(features(o, True)), 1),
        ("mini_vla_k1", lambda o: bc.predict(features(o)), 1),
        ("mini_vla_k3", lambda o: bc.predict(features(o)), 3),
    ]
    for method, predict, chunk in baseline:
        rows.extend(evaluate(env, method, 0, predict, args.eval, chunk))
    for name in ALGORITHMS:
        for seed in args.seeds:
            policy = PPO(name, bc, seed)
            history = policy.train(env, args.steps)
            (out / f"{name}-{seed}.json").write_text(json.dumps(history, indent=2))
            np.savez(out / f"{name}-{seed}.npz", weights=policy.w, bias=policy.b, params=policy.params)
            batch = list(evaluate(env, name, seed, policy.predict, args.eval))
            rows.extend(batch)
            print(args.project, name, seed, f"{sum(r['success'] for r in batch)}/{len(batch)}", flush=True)
    with (out / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cfg = vars(args) | {"output": str(args.output), "mujoco": mujoco.__version__, "numpy": np.__version__}
    (out / "run.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
