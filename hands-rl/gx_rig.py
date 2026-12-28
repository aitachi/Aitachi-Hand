"""Articulated fixed-carpus export and system identification. No kinematic fingertip replay."""

import mujoco as mj
import numpy as np
import pybullet as p

from cg import write
from gx import OUT
from nx_control import engine

IDS = list(range(16))


def rot(q):
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


def xyzw(q):
    return np.roll(q, -1).tolist()


def build(e, mu=1.2, rho=0.002):
    m = e.m
    p.resetSimulation()
    p.setTimeStep(0.002)
    p.setGravity(0, 0, -9.81)
    p.setPhysicsEngineParameter(numSolverIterations=80, contactBreakingThreshold=0.0003)
    z = mj.MjData(m)
    mj.mj_forward(m, z)
    b0 = m.body("right_R-Carpals_8d1f1041").id
    links = list(m.jnt_bodyid[:16])
    assert links == list(range(b0 + 1, b0 + 17))
    parent = []
    pos = []
    ori = []
    inertia = []
    io = []
    cols = []
    for j, b in enumerate(links):
        par = m.body_parentid[b]
        parent.append(int(par - b0))
        off = m.jnt_pos[j]
        origin = m.body_pos[b] + rot(m.body_quat[b]) @ off
        if par != b0:
            origin -= m.jnt_pos[par - b0 - 1]
        pos.append(origin.tolist())
        ori.append(xyzw(m.body_quat[b]))
        inertia.append((m.body_ipos[b] - off).tolist())
        io.append(xyzw(m.body_iquat[b]))
        g = next(
            i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_contype[i]
        )
        h = m.geom_dataid[g]
        first = m.mesh_vertadr[h]
        cols.append(
            p.createCollisionShape(
                p.GEOM_MESH,
                vertices=m.mesh_vert[first : first + m.mesh_vertnum[h]].tolist(),
                collisionFramePosition=m.geom_pos[g] - off,
                collisionFrameOrientation=xyzw(m.geom_quat[g]),
            )
        )
    hand = p.createMultiBody(
        baseMass=0,
        basePosition=z.xpos[b0],
        baseOrientation=xyzw(z.xquat[b0]),
        linkMasses=m.body_mass[links].tolist(),
        linkCollisionShapeIndices=cols,
        linkVisualShapeIndices=[-1] * 16,
        linkPositions=pos,
        linkOrientations=ori,
        linkInertialFramePositions=inertia,
        linkInertialFrameOrientations=io,
        linkParentIndices=parent,
        linkJointTypes=[p.JOINT_REVOLUTE] * 16,
        linkJointAxis=m.jnt_axis[:16].tolist(),
    )
    assert p.getNumJoints(hand) == 16
    for j, b in enumerate(links):
        p.changeDynamics(
            hand,
            j,
            localInertiaDiagonal=m.body_inertia[b].tolist(),
            linearDamping=0,
            angularDamping=0,
            collisionMargin=0.00001,
            lateralFriction=np.sqrt(mu),
            jointLowerLimit=m.jnt_range[j, 0],
            jointUpperLimit=m.jnt_range[j, 1],
        )
    return hand


def reset(hand, q):
    for j, v in enumerate(q):
        p.resetJointState(hand, j, float(v))


def command(hand, u, g):
    p.setJointMotorControlArray(
        hand,
        IDS,
        p.POSITION_CONTROL,
        targetPositions=u.tolist(),
        positionGains=np.broadcast_to(g[0], (16,)).tolist(),
        velocityGains=np.broadcast_to(g[1], (16,)).tolist(),
        forces=[g[2] if len(g) > 2 else 1.0] * 16,
    )


def fk(e, h):
    m = e.m
    rng = np.random.default_rng(802)
    data = mj.MjData(m)
    errors = []
    for _ in range(20):
        q = rng.uniform(*m.jnt_range[:16].T)
        data.qpos[:16] = q
        mj.mj_forward(m, data)
        reset(h, q)
        states = p.getLinkStates(h, IDS, computeForwardKinematics=True)
        for j, s in enumerate(states):
            b = m.jnt_bodyid[j]
            target = data.xpos[b] + data.xmat[b].reshape(3, 3) @ m.jnt_pos[j]
            errors.append(
                [
                    np.linalg.norm(s[4] - target),
                    np.linalg.norm(
                        np.array(p.getMatrixFromQuaternion(s[5])) - data.xmat[b]
                    ),
                ]
            )
    return np.max(errors, axis=0)


def excite(e, seed):
    m = e.m
    d = mj.MjData(m)
    rng = np.random.default_rng(seed)
    q = m.jnt_range[:16].mean(1)
    u = q + rng.uniform(-0.11, 0.11, (8, 16))
    path = np.repeat(u, 70, axis=0)
    d.qpos[:16] = q
    save = m.opt.disableflags
    try:
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
        x = []
        for a in path:
            d.ctrl[e.a] = a
            mj.mj_step(m, d)
            x.append(d.qpos[:16].copy())
    finally:
        m.opt.disableflags = save
    return q, path, np.array(x)


def errors(h, test, g):
    q, path, x = test
    reset(h, q)
    y = []
    for a in path:
        command(h, a, g)
        p.stepSimulation()
        y.append([s[0] for s in p.getJointStates(h, IDS)])
    return np.sqrt(np.mean(np.square(y - x), axis=0))


def calibrate():
    p.connect(p.DIRECT)
    e = engine(28)
    h = build(e)
    check = fk(e, h)
    print("FK", check, flush=True)
    assert max(check) < 1e-5
    train = excite(e, 774)
    test = excite(e, 775)
    rows = []
    for alpha in [0.025, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.38]:
        for beta in [0.3, 0.45, 0.6, 0.75, 0.9, 1.0]:
            g = [alpha, beta]
            rows.append([g, errors(h, train, g).tolist()])
    best = min(rows, key=lambda v: sum(v[1]))[0]
    report = {
        "fk": check.tolist(),
        "grid": rows,
        "best": best,
        "default": errors(h, test, [0.1, 1.0]).tolist(),
        "fitted": errors(h, test, best).tolist(),
    }
    gains = np.tile(best, (16, 1))
    current = np.mean(errors(h, train, gains.T))
    for j in range(16):
        for candidate, _ in sorted(rows, key=lambda row: row[1][j])[:6]:
            tmp = gains.copy()
            tmp[j] = candidate
            value = np.mean(errors(h, train, tmp.T))
            if value < current:
                current = value
                gains = tmp
    report.update(gains=gains.T.tolist(), joint=errors(h, test, gains.T).tolist())
    print(best, np.mean(report["default"]), np.mean(report["fitted"]), flush=True)
    OUT.mkdir(exist_ok=True)
    write(OUT / "rig.json", report)
    p.disconnect()


if __name__ == "__main__":
    calibrate()
