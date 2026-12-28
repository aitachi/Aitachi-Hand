"""Fixed 2 ms drive period, variable integration step. Force from measured velocity change."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pybullet as p

mass = 0.02


def probe(engine, mu, load, speed, angle, scale):
    dt = 0.002 / scale
    g = load / mass
    u = np.array([np.cos(angle), np.sin(angle)])
    if engine == "bullet":
        p.resetSimulation()
        p.setGravity(0, 0, -g)
        p.setTimeStep(dt)
        plane = p.createMultiBody(0, p.createCollisionShape(p.GEOM_PLANE))
        b = p.createMultiBody(
            mass, p.createCollisionShape(p.GEOM_SPHERE, radius=0.01), -1, [0, 0, 0.01]
        )
        for obj in [plane, b]:
            p.changeDynamics(
                obj,
                -1,
                lateralFriction=mu**0.5,
                rollingFriction=0,
                spinningFriction=0,
                linearDamping=0,
                angularDamping=0,
            )
    else:
        cone, ms, ratio = engine.split("_")
        tau = float(ms) / 1000
        m = mj.MjModel.from_xml_string(f"""<mujoco><option timestep="{dt}" cone="{cone}" impratio="{ratio}" gravity="0 0 {-g}"/>
        <default><geom solref="{tau} 1" condim="3" friction="{mu} 0 0"/></default><worldbody>
        <geom type="plane" size="1 1 .01"/><body pos="0 0 .01"><freejoint/>
        <geom type="sphere" size=".01" mass="{mass}"/></body></worldbody></mujoco>""")
        d = mj.MjData(m)
    out = []
    for t in range(440 * scale):
        v = u * (0 if t < 200 * scale else speed)
        if engine == "bullet":
            z = p.getBaseVelocity(b)[0][2]
            if t % scale == 0:
                p.resetBaseVelocity(b, [*v, z], [0, 0, 0])
            v = np.array(p.getBaseVelocity(b)[0][:2])
            p.stepSimulation()
            after = np.array(p.getBaseVelocity(b)[0])
        else:
            z = d.qvel[2]
            if t % scale == 0:
                d.qvel[:2] = v
                d.qvel[3:] = 0
            v = d.qvel[:2].copy()
            mj.mj_step(m, d)
            after = d.qvel[:3].copy()
        if t >= 200 * scale:
            force = mass / dt * (after - [*v, z - g * dt])
            out.append([force[2], -u @ force[:2], z, after[2]])
    rows = []
    for window in np.array(out).reshape(6, 40 * scale, 4):
        normal, drag, before, after = window.T
        assert abs(normal.mean() - load - mass * (after[-1] - before[0]) / 0.08) < 1e-10
        rows.append(
            [
                normal.mean(),
                drag.mean(),
                before[0],
                after[-1],
                np.mean(abs(normal) < 1e-8),
                normal.max(),
                np.max(abs(after)),
            ]
        )
    return [engine, mu, load, speed, angle, scale, rows]


if __name__ == "__main__":
    from itertools import product

    p.connect(p.DIRECT)
    try:
        # 36 unseen load/speed/mu combinations, heading and command period fixed.
        rows = [
            probe(*a)
            for a in product(
                ("bullet", "elliptic_20_1", "elliptic_4_2"),
                (0.5, 1.0, 1.25),
                (0.12, 0.25, 0.6),
                (0.015, 0.12, 0.4, 0.8),
                (np.pi / 7,),
                (1, 4, 8),
            )
        ]
        Path("handoff/fine122.json").write_text(json.dumps(rows, allow_nan=False))
    finally:
        p.disconnect()
