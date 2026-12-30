import gymnasium as gym
import gymnasium_robotics as gr
import numpy as np
import time, json, sys
from pathlib import Path

gym.register_envs(gr)
tasks = "CartPole-v1 Pendulum-v1 Acrobot-v1 Hopper-v5 Walker2d-v5 HalfCheetah-v5 Ant-v5 Humanoid-v5 FetchReachDense-v4 FetchPushDense-v4 FetchPickAndPlaceDense-v4 AdroitHandDoor-v2".split()


def obs(o):
    if isinstance(o, dict):
        o = np.concatenate([o["observation"], o["desired_goal"] - o["achieved_goal"]])
    return np.append(np.tanh(o), 1.0)


def episode(env, w, seed, mode, lag=0):
    rng = np.random.default_rng(seed + 1100000)
    x = obs(env.reset(seed=seed)[0])
    disc = hasattr(env.action_space, "n")
    ret = orders = 0
    prev = cur = x
    queue = {}
    age = 0
    for j in range(96):
        err = rng.normal(0, 0.035, len(x))
        drop = rng.random() < 0.1
        pred = cur + 0.65 * (cur - prev)
        drift = np.linalg.norm(w @ (pred - cur))
        buy = (
            mode == "full"
            or (mode == "period" and j % 3 == 0)
            or (mode == "adaptive" and (drift > 0.045 or age >= 3))
        )
        if j and buy:
            orders += 1
            if not drop:
                queue[j + lag] = x + err
        if mode == "clean":
            z = x
        elif j in queue:
            z = queue.pop(j)
            age = 0
        else:
            z = np.clip(pred, -1, 1)
            age += 1
        prev, cur = cur, z
        a = w @ z
        u = int(a.argmax()) if disc else np.tanh(a) * env.action_space.high
        o, r, d, t, info = env.step(u)
        ret += r
        if d or t:
            break
        x = obs(o)
    return float(ret), orders, j + 1


def experiment(pair):
    idx, seed = pair
    dest = Path(f"runs/gym{idx}_{seed}.json")
    if dest.exists():
        return
    env = gym.make(tasks[idx])
    rng = np.random.default_rng(seed)
    x = obs(env.reset(seed=seed)[0])
    n = (
        env.action_space.n
        if hasattr(env.action_space, "n")
        else env.action_space.shape[0]
    )
    w = rng.normal(0, 0.08, (n, len(x)))
    trace = []
    start = time.monotonic()
    for it in range(8):
        directions = rng.normal(size=(4, *w.shape))
        rows = np.array(
            [
                [
                    episode(
                        env, w + sign * 0.08 * u, seed * 1000 + it * 10 + k, "clean"
                    )
                    for sign in [1, -1]
                ]
                for k, u in enumerate(directions)
            ]
        )
        diff = rows[:, 0, 0] - rows[:, 1, 0]
        w += (
            0.03
            * (directions * diff[:, None, None]).mean(0)
            / (rows[:, :, 0].std() + 1e-7)
        )
        trace.append([rows[:, :, 0].mean(), rows[:, :, 2].sum()])
    elapsed = time.monotonic() - start
    results = {}
    for lag in (0, 3):
        for mode in ("full", "period", "adaptive", "clean", "none"):
            results[mode + str(lag)] = [
                episode(env, w, 800000 + seed * 10 + k, mode, lag) for k in range(3)
            ]
    env.close()
    dest.write_text(
        json.dumps(
            dict(
                task=tasks[idx],
                seed=seed,
                trace=trace,
                seconds=elapsed,
                w=w.tolist(),
                results=results,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    from multiprocessing import Pool

    with Pool(4) as p:
        p.map(
            experiment,
            [(i, s) for s in range(1540, 1560) for i in reversed(range(12))],
            chunksize=1,
        )
