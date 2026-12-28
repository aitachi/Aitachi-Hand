"""Paired loaded joint-command replay, no teleportation after initialization."""

from multiprocessing import Pool

import numpy as np
import pybullet as p

from bare import score
from cg import read, write
from cg_core import FRICTION
from gx import OUT, PolicyTrial, prepare
from gx_eval import cases
from gx_rig import IDS, build, command, reset
from gx_rig import rot as matrix
from nx_control import fillet


def physics(
    e,
    case,
    gain,
    soft=0,
    contact_damping=4.0,
    normal_trace=None,
    *,
    substeps=1,
    hold=1,
    loads=None,
):
    d, j, seed, _, _, _, shape = case
    h = build(e, *FRICTION[j])
    if substeps not in (1, 2) or hold not in (1, 2):
        raise ValueError("unsupported integration or command interval")
    p.setTimeStep(0.002 / substeps)
    if soft:
        for jnt in IDS:
            p.changeDynamics(
                h, jnt, contactStiffness=soft, contactDamping=contact_damping
            )
    margin = 0.00001
    stiffness = 0
    damping = 0
    mu, rho = FRICTION[j]
    m = e.m

    def body(col, pos, mass=0, rot=(0, 0, 0, 1)):
        uid = p.createMultiBody(mass, col, -1, pos, rot)
        p.changeDynamics(
            uid,
            -1,
            lateralFriction=mu**0.5,
            rollingFriction=rho / mu**0.5 if mass and col == cap_shape else 0.0,
            spinningFriction=0.0002 / mu**0.5 if mass else 0.0,
            linearDamping=0,
            angularDamping=0,
            restitution=0,
        )
        if stiffness:
            p.changeDynamics(
                uid, -1, contactStiffness=stiffness, contactDamping=damping
            )
        return uid

    if shape == "round":
        cap_shape = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=e.diameter * 0.0005, height=0.012
        )
    elif shape.startswith("fillet"):
        cap_shape = p.createCollisionShape(
            p.GEOM_MESH,
            vertices=[
                [*v, z]
                for v in fillet(int(shape[6:]) * 0.01) * d * 0.0005
                for z in (-0.006, 0.006)
            ],
        )
    else:
        n = 6 if shape == "hex" else 64
        ratio = {"mild": 0.99, "oval": 0.96}.get(shape, 1)
        r = e.diameter * 0.0005
        vertices = [
            [r * np.cos(a), r * ratio * np.sin(a), z]
            for a in np.arange(n) * 2 * np.pi / n
            for z in (-0.006, 0.006)
        ]
        cap_shape = p.createCollisionShape(p.GEOM_MESH, vertices=vertices)
    stand = body(
        p.createCollisionShape(p.GEOM_CYLINDER, radius=0.009, height=0.174),
        [0, 0, 0.087],
    )
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    cap = body(
        cap_shape,
        [*rng.uniform(-0.00065, 0.00065, 2), 0.1801],
        m.body("lid").mass[0],
        p.getQuaternionFromEuler([0, 0, angle]),
    )
    p.changeDynamics(cap, -1, localInertiaDiagonal=m.body("lid").inertia.tolist())
    if shape != "round":
        p.changeDynamics(cap, -1, collisionMargin=margin)
    xy = np.array(p.getBasePositionAndOrientation(cap)[0][:2])
    q = e.pre[0] + (xy + e.error) @ e.shifts[:, 0] / 0.00045
    reset(h, np.r_[q, np.zeros(6)])
    tips = [int(np.flatnonzero(m.jnt_bodyid == m.geom_bodyid[g])[0]) for g in e.t]
    local = [
        m.geom_pos[g] - m.jnt_pos[j] + matrix(m.geom_quat[g]) @ a
        for g, j, a in zip(e.t, tips, e.local)
    ]
    prev = angle
    total = 0
    state = None
    while True:
        u = yield state
        x = np.zeros(43)
        if e.i % hold == 0:
            command(h, u, gain)
        for _ in range(substeps):
            p.stepSimulation()
            if loads is not None:
                f = [0.0, 0.0, 0.0]
                for cp in p.getContactPoints(bodyA=cap, bodyB=h):
                    if cp[4] in tips:
                        f[tips.index(cp[4])] += cp[9]
                loads.append(f)
        joints = p.getJointStates(h, IDS)
        x[:16] = [s[0] for s in joints]
        state = (x, [s[1] for s in joints])
        for i, s in enumerate(p.getLinkStates(h, tips, computeForwardKinematics=True)):
            site = (
                s[4]
                + np.array(p.getMatrixFromQuaternion(s[5])).reshape(3, 3) @ local[i]
            )
            x[38 + i] = np.arctan2(site[1], site[0])
        pos, rot = p.getBasePositionAndOrientation(cap)
        x[16:19] = pos
        x[19:23] = np.roll(rot, 1)
        x[23:26], x[26:29] = p.getBaseVelocity(cap)
        yaw = p.getEulerFromQuaternion(rot)[2]
        total += (yaw - prev + np.pi) % (2 * np.pi) - np.pi
        prev = yaw
        x[41] = np.degrees(total)
        x[42] = 1 - 2 * (rot[0] ** 2 + rot[1] ** 2)
        for c in p.getContactPoints(bodyA=cap):
            if c[2] == stand:
                x[36] += 1
            elif c[2] == h and c[4] in tips:
                i = tips.index(c[4])
                x[29 + i] += c[9]
                force = (
                    np.array(c[7]) * c[9]
                    + np.array(c[11]) * c[10]
                    + np.array(c[13]) * c[12]
                )
                dx, dy, _ = np.subtract(c[5], pos)
                x[32 + i] += dx * force[1] - dy * force[0]
                if normal_trace is not None:
                    normal_trace[e.i, i] += c[9] * (dx * c[7][1] - dy * c[7][0])
            else:
                x[37] += 1


def replay(e, case, gain, soft=0):
    sim = physics(e, case, gain, soft)
    next(sim)
    track = np.zeros((e.i, 43))
    for t, u in enumerate(np.pad(e.command[: e.i], ((0, 0), (0, 6)))):
        track[t], _ = sim.send(u)
        pos = track[t, 16:19]
        if t >= 639 and not 0.18 <= pos[2] <= 0.2:
            break
    y = track[: t + 1]
    r = score(y)
    r["joint_rmse"] = np.sqrt(
        np.mean((y[:, :16] - e.x[: t + 1, :16]) ** 2, axis=0)
    ).tolist()
    r["max_z"] = float(y[:, 18].max())
    return r


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    trial = PolicyTrial("4")
    source = trial.run(c)
    return [
        c,
        source,
        replay(trial.e, c, [0.1, 1.0]),
        replay(trial.e, c, read(OUT / "rig.json")["best"]),
        replay(trial.e, c, read(OUT / "rig.json")["gains"]),
    ]


if __name__ == "__main__":
    ds = [25, 26, 28, 30, 31]
    shapes = ["round", "oval", "fillet90", "fillet65", "hex"]
    prepare(ds, shapes)
    with Pool(9) as pool:
        result = pool.map(
            run,
            [c for c in cases(ds) if c[-1] in shapes and c[1] in [0, 3]],
            chunksize=1,
        )
    write(OUT / "loaded.json", result)
    print([sum(row[i]["ok"] for row in result) for i in [1, 2, 3, 4]])
