"""Held-out seeds. Run from hands-rl with the coin_v2 requirements."""

import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np
from envs.coin_v2 import AitachiCoinV2, AitachiCoinEnv, controller, ASSETS

SCENARIOS = {
    "v1_static": {},
    "static": {},
    "random": {},
    "stroke": {},
    "double_jitter": dict(jitter=2.0),
    "mu035": dict(palm_mu=0.35),
    "mu050": dict(palm_mu=0.5),
    "mu120": dict(palm_mu=1.2),
}


def evaluate(name):
    env = (
        AitachiCoinEnv(targets_path=ASSETS / "gesture_targets.json")
        if name == "v1_static"
        else AitachiCoinV2(**SCENARIOS[name])
    )
    rows = []
    for seed in range(10000, 10100):
        rng = np.random.default_rng(seed)
        env.reset(seed=seed)
        peak = drift = 0.0
        while True:
            if name.endswith("static"):
                a = np.zeros(16)
            elif name == "random":
                a = rng.uniform(-1, 1, 16)
            else:
                a = controller(env)
            obs, reward, done, timeout, info = env.step(a)
            assert np.isfinite(obs).all() and np.isfinite(reward)
            peak = max(peak, info["max_penetration_mm"])
            drift = max(drift, info.get("drift_mm", 0))
            if done or timeout:
                break
        success = bool(info["is_success"])
        if success and name != "v1_static":
            assert env.still >= 5 and info["spin_deg"] <= -360 and peak <= 2.0
        rows.append(
            dict(
                seed=seed,
                success=success,
                drop=bool(info["drop"]),
                deg=round(float(info["spin_deg"]), 3),
                seconds=info["arrival_time"],
                max_penetration=round(float(peak), 4),
                max_drift=round(drift, 3) if name != "v1_static" else None,
            )
        )
    env.close()
    print(name, sum(r["success"] for r in rows), flush=True)
    return name, rows


if __name__ == "__main__":
    with mp.Pool(4) as pool:
        rows = dict(pool.map(evaluate, SCENARIOS))
    stats = {}
    for key, values in rows.items():
        times = [r["seconds"] for r in values if r["success"]]
        stats[key] = dict(
            n=len(values),
            success=len(times),
            drop=sum(r["drop"] for r in values),
            median_abs_deg=round(float(np.median([abs(r["deg"]) for r in values])), 2),
            median_s=round(float(np.median(times)), 3) if times else None,
            peak_penetration_mm=max(r["max_penetration"] for r in values),
            peak_drift_mm=max(r["max_drift"] for r in values)
            if key != "v1_static"
            else None,
        )
    for name, data in (("trials", rows), ("metrics", stats)):
        (ASSETS / (name + ".json")).write_text(
            json.dumps(dict(mujoco=mujoco.__version__, results=data), indent=1) + "\n"
        )
