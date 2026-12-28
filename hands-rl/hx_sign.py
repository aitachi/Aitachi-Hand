"""Check Bullet force direction on body A against horizontal momentum change."""

import numpy as np
import pybullet as p

from cg import write
from hx import OUT


def run(angle):
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(0.002)
    plane = p.createMultiBody(0, p.createCollisionShape(p.GEOM_PLANE))
    body = p.createMultiBody(
        1, p.createCollisionShape(p.GEOM_SPHERE, radius=0.1), -1, [0, 0, 0.1]
    )
    for b in [plane, body]:
        p.changeDynamics(
            b,
            -1,
            lateralFriction=0.6,
            rollingFriction=0,
            spinningFriction=0,
            linearDamping=0,
            angularDamping=0,
        )
    p.resetBaseVelocity(body, [np.cos(angle), np.sin(angle), 0])
    peak = 0.0
    spins = []
    for _ in range(12):
        before = np.array(p.getBaseVelocity(body)[0])
        omega = np.array(p.getBaseVelocity(body)[1])
        p.stepSimulation()
        dv = np.array(p.getBaseVelocity(body)[0]) - before
        dw = np.array(p.getBaseVelocity(body)[1]) - omega
        f = np.zeros(3)
        for c in p.getContactPoints(bodyA=body, bodyB=plane):
            f += np.array(c[11]) * c[10] + np.array(c[13]) * c[12]
        peak = max(peak, float(np.linalg.norm(dv[:2] - 0.002 * f[:2])))
        spins.append(float(np.dot(dw, np.cross([0.0, 0.0, -0.1], f))))
    assert peak < 1e-8 and sum(spins) > 0
    return [float(angle), peak, sum(spins)]


if __name__ == "__main__":
    p.connect(p.DIRECT)
    try:
        rows = [run(a) for a in np.arange(8) * np.pi / 4]
        write(OUT / "sign.json", rows)
        print(max(r[1] for r in rows))
    finally:
        p.disconnect()
