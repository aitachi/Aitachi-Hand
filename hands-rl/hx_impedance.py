"""Velocity-controlled sphere on a plane. Force from measured velocity change."""

import json
from itertools import product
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
    for t in range(240):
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
    return [engine, mu, load, speed, angle, *np.mean(out, axis=0).tolist()]


def summary(rows):
    a = np.array([r[5:] for r in rows])
    return a[:, 1] / a[:, 0], np.abs(a[:, 0] / np.array([r[2] for r in rows]) - 1)


def run():
    train = list(
        product((0.6, 1.2), (0.2, 0.8), (0.005, 0.05, 0.2, 0.6), (0, np.pi / 4))
    )
    blind = list(
        product(
            (0.45, 0.9, 1.35),
            (0.15, 0.4, 1.0),
            (0.01, 0.08, 0.3, 0.75),
            np.pi / 8 + np.arange(4) * np.pi / 2,
        )
    )
    candidates = [
        f"elliptic_{ms}_{ratio}"
        for ms, ratio in product((4, 6, 8, 12, 16, 20), (1, 2, 5, 10, 25, 50, 100))
    ]
    data = {e: [probe(e, *x) for x in train] for e in ["bullet", *candidates]}
    ref, _ = summary(data["bullet"])

    def score(e):
        r, err = summary(data[e])
        return np.mean(abs(r - ref)) if max(err) <= 0.05 else np.inf

    chosen = min(candidates, key=score)
    assert np.isfinite(score(chosen))
    print("locked", chosen, score(chosen), flush=True)
    test = {
        e: [probe(e, *x) for x in blind]
        for e in dict.fromkeys(["bullet", "elliptic_20_1", "elliptic_4_1", chosen])
    }
    Path("handoff/impedance.json").write_text(
        json.dumps([data, chosen, test], allow_nan=False)
    )


if __name__ == "__main__":
    p.connect(p.DIRECT)
    try:
        run()
    finally:
        p.disconnect()
