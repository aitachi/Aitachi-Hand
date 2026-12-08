"""Placement/physics probe for the coin & stick twirl envs.

Usage: PYTHONPATH=. python scripts/obj_probe.py [task]
Prints nominal placement, initial penetration, and zero-action static hold
over a full episode, plus a random-action finiteness check.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs import TASKS  # noqa: E402


def probe(task: str):
    import gymnasium as gym
    env = gym.make(TASKS[task])
    obs, info = env.reset(seed=1101)
    core = env.unwrapped.core
    nominal = core.placement[core.scene_key]
    print(f"== {task} ==")
    print("obs_dim", obs.shape, "act_dim", env.action_space.shape)
    print("nominal center", np.round(nominal["center"], 4), "quat", np.round(nominal["quat"], 4))
    print("reset: pen_mm %.3f  obj_z %.4f  palm_dist %.3f" % (
        info["max_penetration_mm"], info["object_height"],
        float(np.linalg.norm(core.object_position() - core.palm_position()))))
    heights, pens, spins = [], [], []
    rng = np.random.default_rng(0)
    for t in range(150):
        obs, r, term, trunc, info = env.step(np.zeros(env.action_space.shape))
        heights.append(info["object_height"])
        pens.append(info["max_penetration_mm"])
        spins.append(info["spin_deg"])
        if term or trunc:
            print(f"  episode ended at t={t} success={info['is_success']} drop={info['drop']}")
            break
    print("zero-action: z_min %.4f z_end %.4f  pen_max %.3f  spin_end %.2f deg" % (
        min(heights), heights[-1], max(pens), spins[-1]))
    env.reset(seed=7)
    worst_pen, finite_ok = 0.0, True
    for t in range(150):
        obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, env.action_space.shape))
        worst_pen = max(worst_pen, info["max_penetration_mm"])
        if not np.isfinite(obs).all():
            finite_ok = False
            print("  NONFINITE obs at t", t)
            break
    print("random-action: finite", finite_ok, "pen_max %.3f" % worst_pen)
    env.close()


if __name__ == "__main__":
    for task in (sys.argv[1:] or ["coin", "stick"]):
        probe(task)
