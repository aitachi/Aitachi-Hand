"""Clockwise roll on the V2 hand. All three optimizers use the same servo interface."""

import numpy as np
from envs.coin_v2 import AitachiCoinV2, BEST

# Abduction, MCP and sum of MCP/PIP at the start and end of a sweep.
CENTRE = np.array(
    [
        -0.09,
        1.54,
        3.44,
        -0.21,
        1.78,
        3.44,
        0.19,
        1.78,
        3.44,
        0.10,
        1.54,
        3.44,
        0.14,
        11,
        0.59,
        0.08,
    ]
)
WIDTH = np.array(
    [
        0.22,
        0.14,
        0.08,
        0.22,
        0.14,
        0.08,
        0.22,
        0.14,
        0.08,
        0.22,
        0.14,
        0.08,
        0.10,
        5,
        0.19,
        0.16,
    ]
)


def wave(params):
    params = np.asarray(params)
    left, right = params[:6], params[6:12]
    lift, k, end, delay = params[-4:]
    t = np.arange(round(k)) / round(k)
    u = np.where(
        t < end, (t - 0.08) / (end - 0.08), 1 - (t - end - 0.05) / (0.95 - end)
    ).clip(0, 1)
    q = left + (right - left) * u[:, None]
    q[:, [2, 5]] -= q[:, [1, 4]]
    q[t >= end + delay, 2] -= lift
    q[t >= end - delay, 5] -= lift
    return q


def action(env, cycle):
    brake = env.brake_at
    q = cycle[(env.step_count if brake is None else brake) % len(cycle)].copy()
    if brake is not None:
        q[[2, 5]] -= 0.18
    c = env.core
    a = np.zeros(16, np.float32)
    a[7:13] = np.clip(
        2 * (q - c.hold_pose[7:13]) / c.joint_span[7:13] / env.residual_scale, -1, 1
    )
    return a


def rollout(env, params, seed, limit=150):
    env.reset(seed=seed)
    cycle = wave(params)
    pen = drift = back = air = 0
    for _ in range(limit):
        old = env.spin_acc
        _, _, done, tr, info = env.step(action(env, cycle))
        pen = max(pen, info["max_penetration_mm"])
        drift = max(drift, info["drift_mm"])
        back += max(0, env.spin_acc - old)
        air += int(not info["supported"])
        if done or tr:
            break
    success = bool(info["is_success"])
    failed = done and not success
    # Signed net angle, penalize slip and premature loss; bonus only for a settled turn.
    reward = (
        -env.spin_acc
        - 0.4 * back
        - 0.025 * drift
        - 0.25 * pen
        - 0.02 * air
        - 5 * failed
        + success * (4.0 + (150 - env.step_count) / 50)
    )
    return dict(
        seed=seed,
        reward=float(reward),
        deg=float(-info["spin_deg"]),
        success=success,
        drop=bool(info["drop"]),
        failure=failed,
        peak_mm=float(pen),
        drift_mm=float(drift),
        air=air,
        contacts=env.touches,
        still=env.still,
        steps=env.step_count,
    )


instance = None


def probe(job):
    global instance
    if instance is None:
        instance = AitachiCoinV2(palm_mu=1.2)
    par, seed = job
    return rollout(instance, par, seed, 85)


if __name__ == "__main__":
    import multiprocessing as mp, json
    import sys

    fast = "--fast" in sys.argv
    if fast:
        rng = np.random.default_rng(401)
        mean = np.array(list(map(json.loads, open("grip/pilot.jsonl")))[-1]["mean"])
        CENTRE = mean.copy()
        CENTRE[13] = 8.5
        WIDTH = np.array(
            [
                0.2,
                0.2,
                0.08,
                0.16,
                0.2,
                0.08,
                0.22,
                0.2,
                0.08,
                0.22,
                0.2,
                0.08,
                0.11,
                2.5,
                0.18,
                0.18,
            ]
        )
        mean[13] = 8
        std = WIDTH * 0.35
    else:
        rng = np.random.default_rng(87)
        mean = CENTRE.copy()
        std = WIDTH * 0.55
    with mp.Pool(6) as pool:
        for gen in range(36 if fast else 24):
            pars = np.clip(
                mean + rng.normal(size=(64 if fast else 48, len(mean))) * std,
                CENTRE - WIDTH,
                CENTRE + WIDTH,
            )
            pars[0] = mean
            rows = pool.map(
                probe, [(p, 500 + gen * 4 + i % 4) for i, p in enumerate(pars)]
            )
            rank = np.argsort([-row["reward"] for row in rows])
            top = pars[rank[:8]]
            mean = 0.25 * mean + 0.75 * top.mean(0)
            std = np.maximum(WIDTH * 0.06, 0.25 * std + 0.75 * top.std(0))
            print(
                json.dumps(
                    dict(
                        gen=gen,
                        best=rows[rank[0]],
                        p=pars[rank[0]].tolist(),
                        mean=mean.tolist(),
                    )
                ),
                flush=True,
            )
