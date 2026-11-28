"""Full official ORCA v2 collision hand with passive objects and a retractable support."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np


def make(scene, knob=False):
    spec = mj.MjSpec.from_file(str(scene))
    spec.option.gravity = [0, 0, -9.81]
    obj = spec.worldbody.add_body(
        name="test_piece", pos=[0.083, 0.046, 0.240] if knob else [0.083, 0.059, 0.246]
    )
    if knob:
        obj.add_joint(
            name="test_joint",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[1, 0, 0],
            limited=0,
            damping=0.0006,
        )
    else:
        obj.add_freejoint(name="test_joint")
    obj.add_geom(
        name="piece",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[0.018, 0.044, 0],
        quat=[0.70710678, 0, 0.70710678, 0],
        mass=0.045,
        contype=2,
        conaffinity=1,
        friction=[1.1, 0.015, 0.001],
    )
    if knob:
        for sign in (-1, 1):
            obj.add_geom(
                name="fin" + str(sign),
                type=mj.mjtGeom.mjGEOM_BOX,
                pos=[0, sign * 0.021, 0],
                size=[0.035, 0.004, 0.006],
                mass=0.003,
            )
    else:
        stand = spec.worldbody.add_body(
            name="cradle", mocap=True, pos=[0.083, 0.059, 0.223]
        )
        stand.add_geom(
            name="support",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.034, 0.014, 0.005],
            contype=4,
            conaffinity=2,
        )
    return spec.compile()


def reset(m, seed, knob=False):
    d = mj.MjData(m)
    rand = np.random.default_rng(seed)
    if knob:
        d.joint("test_joint").qpos[:] = rand.uniform(-0.09, 0.09)
    else:
        d.joint("test_joint").qpos[0:2] += rand.uniform(-0.002, 0.002, 2)
    mj.mj_forward(m, d)
    return d


def fingers(m, d):
    names = set()
    target = m.body("test_piece").id
    for c in d.contact:
        b1, b2 = m.geom_bodyid[c.geom]
        if target in (b1, b2):
            other = b2 if b1 == target else b1
            name = m.body(int(other)).name
            if name.startswith("right_"):
                names.add(name.split("_")[1])
    return names


def command(m, d, level):
    for i in range(m.nu):
        n = m.actuator(i).name
        if "_pip" in n or "_mcp" in n or "_dip" in n:
            d.ctrl[i] = level
        if "thumb_abd" in n:
            d.ctrl[i] = 0.35
        if "thumb_cmc" in n:
            d.ctrl[i] = 0.2


def hold(m, seed, method, disturb):
    d = reset(m, seed)
    dt = m.opt.timestep
    base = d.mocap_pos[m.body("cradle").mocapid[0], 2]
    worst = 0.0
    contact_ticks = 0
    triggered = False
    recovery = None
    slip = False
    peak_slip = 0.0
    trigger_s = None
    terminal = "horizon"
    for step in range(round(4.3 / dt)):
        t = step * dt
        level = (
            1.25 if method == "firm" or triggered else 0.78 if method != "open" else 0
        )
        command(m, d, level * min(t / 0.6, 1))
        if method == "open":
            d.ctrl[:] = 0
        if step == round(1.0 / dt):
            release_pose = d.body("test_piece").xpos.copy()
        if step == round(1.74 / dt):
            settled = d.body("test_piece").xpos.copy()
        if t >= 1.0:
            d.mocap_pos[m.body("cradle").mocapid[0], 2] = base - min(
                0.20, (t - 1) * 0.8
            )
        d.xfrc_applied[m.body("test_piece").id, 0] = disturb * (1.85 <= t < 1.98)
        mj.mj_step(m, d)
        if abs(d.time - (step + 1) * dt) > 1e-6 or not np.isfinite(d.qpos).all():
            terminal = "numerical_failure"
            break
        if t >= 1.0:
            drift = float(np.linalg.norm(d.body("test_piece").xpos - release_pose))
            worst = max(worst, drift)
            if drift > 0.10:
                terminal = "dropped"
                break
            if t >= 1.75:
                shift = float(np.linalg.norm(d.body("test_piece").xpos - settled))
                peak_slip = max(peak_slip, shift)
                slip = slip or shift > 0.007
                if method == "feedback" and slip and not triggered:
                    triggered = True
                    trigger_s = t - 1.85
            if (
                t >= 1.3
                and len(fingers(m, d) & {"index", "middle", "ring", "pinky", "thumb"})
                >= 2
            ):
                contact_ticks += 1
            if (
                disturb
                and t >= 1.98
                and slip
                and shift < 0.007
                and np.linalg.norm(d.joint("test_joint").qvel[:3]) < 0.015
                and recovery is None
            ):
                recovery = t - 1.98
    frac = contact_ticks / round(3 / dt)
    return dict(
        task="hold",
        seed=seed,
        method=method,
        condition=disturb,
        success=int(terminal == "horizon" and worst < 0.025 and frac >= 0.90),
        terminal=terminal,
        elapsed_s=d.time,
        max_drift_mm=1000 * worst,
        multi_digit_fraction=frac,
        triggered=int(triggered),
        recovery_s=recovery,
        peak_slip_mm=1000 * peak_slip,
        trigger_relative_pulse_s=trigger_s,
        angle_error_rad=None,
    )


def candidate_control(m, d, level, thumb):
    command(m, d, level)
    for i in range(m.nu):
        name = m.actuator(i).name
        if "thumb" in name and ("_mcp" in name or "_dip" in name):
            d.ctrl[i] = thumb


def choose_control(m, d, target, shadow, state):
    # Roll out from the same integration state. Only the selected finger command is applied to the live hand.
    kind = mj.mjtState.mjSTATE_INTEGRATION
    mj.mj_getState(m, d, state, kind)
    best = None
    for level, thumb in (
        (0.05, 0.12),
        (0.1, 0.7),
        (0.1, 1.4),
        (0.45, 0.35),
        (0.45, 0.75),
        (0.45, 1.4),
        (0.8, 0.75),
        (1.25, 0.1),
    ):
        mj.mj_setState(m, shadow, state, kind)
        mj.mj_forward(m, shadow)
        candidate_control(m, shadow, level, thumb)
        mj.mj_step(m, shadow, nstep=80)
        if abs(shadow.time - (d.time + 80 * m.opt.timestep)) > 1e-6:
            continue
        error = abs(target - shadow.joint("test_joint").qpos[0])
        cost = error + 0.024 * abs(shadow.joint("test_joint").qvel[0])
        if best is None or cost < best[0]:
            best = (cost, shadow.ctrl.copy())
    return best[1] if best is not None else d.ctrl.copy()


def dial(m, seed, target, predictive=False):
    d = reset(m, seed, True)
    dt = m.opt.timestep
    within = 0
    touched = set()
    integral = 0.0
    if predictive:
        shadow = mj.MjData(m)
        state = np.zeros(mj.mj_stateSize(m, mj.mjtState.mjSTATE_INTEGRATION))
    angle = lambda: float(d.joint("test_joint").qpos[0])
    for step in range(round(2.5 / dt)):
        error = target - angle()
        level = 0.45 if target > 0 else 0.10
        integral = np.clip(integral + error * dt, -0.6, 0.6)
        thumb = np.clip(
            0.50 + 0.65 * error + 0.9 * integral
            if target > 0
            else 0.91 - 0.65 * error - 0.9 * integral,
            0.1,
            1.45,
        )
        if predictive:
            if step % 80 == 0:
                d.ctrl[:] = choose_control(m, d, target, shadow, state)
        else:
            candidate_control(m, d, level, thumb)
        mj.mj_step(m, d)
        if abs(d.time - (step + 1) * dt) > 1e-6:
            raise RuntimeError("knob integration reset")
        touched.update(fingers(m, d))
        within = within + 1 if abs(target - angle()) < 0.06 else 0
    return dict(
        task="knob",
        seed=seed,
        method="shooting_mpc" if predictive else "joint_feedback",
        condition=target,
        success=int(within * dt >= 0.25 and bool(touched)),
        angle_error_rad=abs(target - angle()),
        terminal="horizon",
        elapsed_s=d.time,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene", type=Path)
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("results/orca_contact.csv"))
    args = p.parse_args()
    m = make(args.scene)
    k = make(args.scene, True)
    with args.out.open("w") as f:
        writer = None
        for seed in range(1010, 1010 + args.seeds):
            for row in [
                *(
                    hold(m, seed, method, force)
                    for method in ("open", "light", "firm", "feedback")
                    for force in (0.0, 0.7, 2.0, 10.0)
                ),
                *(
                    dial(k, seed, target, mpc)
                    for target in (-0.28, 0.28)
                    for mpc in (False, True)
                ),
            ]:
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    main()
