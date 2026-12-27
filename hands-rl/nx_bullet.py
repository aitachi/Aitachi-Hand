"""Independent free-body replay using measured fingertip transforms."""

from multiprocessing import Pool

import mujoco as mj
import numpy as np
import pybullet as p

from cg import write
from cg_core import FRICTION, actor
from nx_control import OUT, Trial


def paths(e):
    m = e.m
    data = mj.MjData(m)
    q = np.empty((e.i, 3, 7))
    for i, x in enumerate(e.x[: e.i]):
        data.qpos[:] = x[:23]
        mj.mj_kinematics(m, data)
        mj.mj_fwdPosition(m, data)
        for k, g in enumerate(e.t):
            q[i, k, :3] = data.geom_xpos[g]
            quat = np.empty(4)
            mj.mju_mat2Quat(quat, data.geom_xmat[g])
            q[i, k, 3:] = np.roll(quat, -1)
    return q


def replay(e, j, seed, q, margin):
    p.resetSimulation()
    p.setTimeStep(0.002)
    p.setGravity(0, 0, -9.81)
    p.setPhysicsEngineParameter(numSolverIterations=80, contactBreakingThreshold=0.0003)
    mu, rho = FRICTION[j]
    m = e.m

    def body(col, pos, mass=0, rot=(0, 0, 0, 1)):
        uid = p.createMultiBody(mass, col, -1, pos, rot)
        p.changeDynamics(
            uid,
            -1,
            lateralFriction=mu**0.5,
            rollingFriction=rho / mu**0.5 if mass else 0.0,
            spinningFriction=0.0002 / mu**0.5 if mass else 0.0,
            linearDamping=0,
            angularDamping=0,
            restitution=0,
        )
        return uid

    stand = body(
        p.createCollisionShape(p.GEOM_CYLINDER, radius=0.009, height=0.174),
        [0, 0, 0.087],
    )
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    cap = body(
        p.createCollisionShape(
            p.GEOM_CYLINDER, radius=e.diameter * 0.0005, height=0.012
        ),
        [*rng.uniform(-0.00065, 0.00065, 2), 0.1801],
        m.body("lid").mass[0],
        p.getQuaternionFromEuler([0, 0, angle]),
    )
    p.changeDynamics(cap, -1, localInertiaDiagonal=m.body("lid").inertia.tolist())
    fingers = []
    for a, g in zip(q[0], e.t):
        idx = m.geom_dataid[g]
        start = m.mesh_vertadr[idx]
        vertices = m.mesh_vert[start : start + m.mesh_vertnum[idx]]
        uid = body(
            p.createCollisionShape(p.GEOM_MESH, vertices=vertices.tolist()),
            a[:3],
            rot=a[3:],
        )
        p.changeDynamics(uid, -1, collisionMargin=margin)
        fingers.append(uid)
    trace = []
    for t, row in enumerate(q):
        for uid, a, b in zip(fingers, row, q[min(t + 1, len(q) - 1)]):
            dq = p.getDifferenceQuaternion(a[3:], b[3:])
            axis, ang = p.getAxisAngleFromQuaternion(dq)
            p.resetBasePositionAndOrientation(uid, a[:3], a[3:])
            p.resetBaseVelocity(
                uid, (b[:3] - a[:3]) / 0.002, np.array(axis) * (ang / 0.002)
            )
        p.stepSimulation()
        pos, rot = p.getBasePositionAndOrientation(cap)
        vel, omega = p.getBaseVelocity(cap)
        contacts = p.getContactPoints(bodyA=cap)
        trace.append(
            [
                pos[2],
                p.getEulerFromQuaternion(rot)[2],
                np.linalg.norm(vel),
                np.linalg.norm(omega),
                any(c[2] == stand for c in contacts),
                len({c[2] for c in contacts if c[2] in fingers and c[9] > 0.001}),
            ]
        )
    z, y, v, w, s, n = np.array(trace).T
    spin = float(np.degrees(np.unwrap(y)[-1] - np.unwrap(y)[299]))
    clear = bool(z[300:].min() > 0.182 and not s[300:].any())
    gate = bool(
        len(z) == 4060
        and clear
        and 360 <= spin <= 370
        and w[-100:].max() < 0.1
        and v[-100:].max() < 0.003
        and n[300:].min() >= 2
    )
    return {
        "margin": margin,
        "clear": clear,
        "spin": spin,
        "peak_z": float(z.max()),
        "min_z": float(z[300:].min()),
        "min_pairs": int(n[300:].min()),
        "necessary": gate,
    }


def run(case):
    t = Trial()
    v = t.run(case, actor(OUT / "pi_11.npz"))
    p.connect(p.DIRECT)
    q = paths(t.e)
    v["bullet"] = [replay(t.e, case[1], case[2], q, a) for a in (0.00001, 0.0001)]
    p.disconnect()
    return v


if __name__ == "__main__":
    with Pool(6) as pool:
        rows = pool.map(
            run,
            [
                (d, j, 920000 + d * 100 + j * 10, 20)
                for d in [25, 27, 29, 31]
                for j in range(5)
            ],
            chunksize=1,
        )
    write(OUT / "bullet.json", rows)
    print(sum(r["ok"] for r in rows), sum(r["bullet"][0]["necessary"] for r in rows))
