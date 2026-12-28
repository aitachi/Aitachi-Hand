"""Velocity-controlled sphere on a plane. Force from measured velocity change."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pybullet as p

mass = 0.02
dt = 0.002


def probe(engine, mu, load, speed, angle):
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
    for t in range(440):
        v = u * (0 if t < 200 else speed)
        if engine == "bullet":
            z = p.getBaseVelocity(b)[0][2]
            p.resetBaseVelocity(b, [*v, z], [0, 0, 0])
            p.stepSimulation()
            after = np.array(p.getBaseVelocity(b)[0])
        else:
            z = d.qvel[2]
            d.qvel[:2] = v
            d.qvel[3:] = 0
            mj.mj_step(m, d)
            after = d.qvel[:3].copy()
        if t >= 200:
            force = mass / dt * (after - [*v, z - g * dt])
            out.append([force[2], -u @ force[:2], np.array([-u[1], u[0]]) @ force[:2]])
    return [
        engine,
        mu,
        load,
        speed,
        angle,
        np.asarray(out).reshape(6, 40, 3).mean(1).tolist(),
    ]


if __name__ == "__main__":
    p.connect(p.DIRECT)
    try:
        old = json.loads(Path("handoff/impedance.json").read_text())[2]
        result = [probe(*r[:5]) for block in old.values() for r in block]
        Path("handoff/transient.json").write_text(json.dumps(result, allow_nan=False))
    finally:
        p.disconnect()
