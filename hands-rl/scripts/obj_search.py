"""Grid search for stable zero-action object placement (coin / stick).

Tries candidate palm-local / valley offsets, places the object statically,
steps a full zero-action episode, and reports hold stability metrics.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.obj_common import ObjectHandCore  # noqa: E402


def trial(core: ObjectHandCore, center: np.ndarray, quat: np.ndarray):
    core.reset_state(core.hold_pose, 0.0, None)
    nominal = core.placement[core.scene_key]
    core.place_object(center, quat, 0.0, 0.0, 0.0, rng=None)
    mujoco.mj_forward(core.model, core.data)
    pen0 = core.max_penetration_mm()
    spin = 0.0
    zs, pens = [], []
    axis_local = {"coin": np.array([0.0, 0.0, 1.0]), "stick": np.array([1.0, 0.0, 0.0]),
                  "cap": np.array([1.0, 0.0, 0.0])}[core.scene_key]
    for _ in range(150):
        core.apply_action(np.zeros(core.n_joints), core.hold_pose, 0.3, 0.15)
        palm = core.palm_position()
        op = core.object_position()
        omega = core.object_velocity()[3:]
        held = np.linalg.norm(op - palm) < 0.06
        if held:
            spin += float(omega @ core.spin_axis_world(axis_local)) * core.control_dt
        zs.append(op[2] - palm[2])
        pens.append(core.max_penetration_mm())
    return pen0, pens[len(pens) // 2:], min(zs), zs[-1], spin


def search(scene_key: str, mode: str):
    print(f"== {scene_key} search ({mode}) ==")
    core = ObjectHandCore(scene_key)
    nominal = core.placement[scene_key]
    rng = np.random.default_rng(1101)
    if scene_key in ("coin", "cap"):
        for out_mm in (14, 15, 16):
            for fwd_mm in (28, 30, 32):
                worst = _robust(core, nominal, np.array([out_mm, 0, fwd_mm]) / 1000.0, rng)
                flag = "OK " if worst["spin"] < 25 and worst["drop"] == 0 else "   "
                print(f"{flag} out={out_mm:2d} fwd={fwd_mm:2d} " + _fmt(worst))
    else:
        for out_mm in (15, 16, 17):
            for fwd_mm in (33, 35, 37):
                for dy in (2, 3, 4):
                    worst = _robust(core, nominal, np.array([out_mm, dy, fwd_mm]) / 1000.0, rng)
                    flag = "OK " if worst["spin"] < 25 and worst["drop"] == 0 else "   "
                    print(f"{flag} out={out_mm:2d} fwd={fwd_mm:2d} dy={dy:2d} " + _fmt(worst))


def _robust(core, nominal, local, rng, n=4):
    """Worst-case zero-action behavior over n jittered resets."""
    palm_pos, palm_rot = core._body_world("right_R-Carpals_8d1f1041")
    center = palm_pos + palm_rot @ local
    spins, drops, pens, zends = [], 0, [], []
    for _ in range(n):
        c = center + rng.normal(0, 0.0012, 3)
        pen0, penm, zmin, zend, spin = trial(core, c, nominal["quat"])
        spins.append(abs(np.degrees(spin)))
        drops += 1 if zend < -0.025 else 0
        pens.append(max(penm))
        zends.append(zend)
    return {"spin": max(spins), "drop": drops, "pen": max(pens), "zend": min(zends)}


def _fmt(w):
    return (f"spin<={w['spin']:6.1f}deg drops={w['drop']} pen<={w['pen']:5.2f} "
            f"zend>={w['zend']*1000:6.1f}mm")


if __name__ == "__main__":
    for key in (sys.argv[1:] or ["coin", "stick"]):
        search(key)
