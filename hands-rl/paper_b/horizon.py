from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch as t
import gymnasium as gym
import train as tr
from lag import run, NAMES
from analyze import inference


def check():
    env = gym.make("Pendulum-v1")
    assert env.spec.max_episode_steps == 200
    p = tr.random_panel("pendulum", [17], 0, 16, 5)
    z, e, r = tr.rollout("pendulum", t.zeros((1, 1, 1, 8), device="cuda"), p)
    z = z[0].cpu().numpy()
    u = (2 * (tr.SIG * e[0]).tanh()).cpu().numpy()
    r = r[0].cpu().numpy()
    errors = []
    for j in range(16):
        env.reset(seed=j)
        for i, (_, c, s, q, *_) in enumerate(z[j]):
            env.unwrapped.state = np.array(
                [np.arctan2(float(s), float(c)), float(q) * 8]
            )
            obs, reward, _, truncated, _ = env.step(
                np.array([u[j, i]], dtype=np.float32)
            )
            assert truncated == (i == 199)
            err = abs(reward - 10 * float(r[j, i]))
            if i < 199:
                err = max(
                    err, np.max(abs(obs - z[j, i + 1, 1:4] * np.array([1, 1, 8])))
                )
            errors.append(err)
    env.close()
    print("Gymnasium one-step errors", max(errors), flush=True)
    assert max(errors) < 2e-5
    Path("horizon/check.json").write_text(
        json.dumps(
            dict(gym=gym.__version__, steps=len(errors), max_error=float(max(errors)))
        )
    )


def deterministic():
    # Run the unmodified time-limit wrapper. Equal deterministic starts for all policies.
    env = gym.make("Pendulum-v1")
    w = np.load("horizon/pendulum.npy")
    rows = []
    for a, s, m in np.ndindex(*w.shape[:3]):
        policy = w[a, s, m]
        for j in range(32):
            obs, _ = env.reset(seed=980000 + 32 * s + j)
            total = 0
            for i in range(200):
                c, h, v = obs
                q = v / 8
                mu = np.dot(policy, [1, c, h, q, c * q, h * q, h * c, q * abs(q)])
                obs, reward, done, timeout, _ = env.step(
                    np.array([2 * np.tanh(mu)], np.float32)
                )
                total += reward
            assert timeout
            rows.append(
                dict(
                    algo=tr.ALG[a], seed=s + 7100, arm=NAMES[m], episode=j, score=total
                )
            )
    env.close()
    pd.DataFrame(rows).to_csv("horizon/gym.csv", index=False)


def analyze():
    r = pd.read_csv("horizon/results.csv")
    r["stochastic"] = r.final * 2000
    g = (
        pd.read_csv("horizon/gym.csv")
        .groupby(["algo", "seed", "arm"], as_index=False)
        .score.mean()
    )
    tab = r.merge(g, on=["algo", "seed", "arm"])
    print(tab.groupby(["arm", "algo"])[["stochastic", "score"]].mean().round(3))
    results = []
    for col in ["stochastic", "score"]:
        d = tab.groupby(["seed", "arm"])[col].mean().unstack()
        for a in NAMES[1:]:
            results.append(dict(metric=col, arm=a, **inference(d[a] - d.fixed)))
    out = pd.DataFrame(results)
    out["holm"] = (out.p[:3].sort_values() * [3, 2, 1]).cummax().clip(upper=1)
    out.drop(columns="within_band", inplace=True)
    out.to_csv("horizon/summary.csv", index=False)
    print(out[["metric", "arm", "delta", "lo", "hi", "holm"]].to_string(index=False))


if __name__ == "__main__":
    tr.H = 200
    Path("horizon").mkdir(exist_ok=True)
    check()
    r = run("pendulum", 7100, "horizon")
    tr.write(Path("horizon/results.csv"), r)
    deterministic()
    analyze()
