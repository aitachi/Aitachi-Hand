"""Independent free-body replay using measured fingertip transforms."""

import sys
from multiprocessing import Pool

import mujoco as mj
import numpy as np
import pybullet as p

from bare import score
from cg import write
from cg_core import FRICTION, actor
from rx_control import OUT, Servo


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


def replay(e, j, seed, q, params, screen=False, shape="round"):
    margin, stiffness, damping, mass, delta, *extra = params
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
    fingers = []
    for a, g in zip(q[0], e.t):
        idx = m.geom_dataid[g]
        start = m.mesh_vertadr[idx]
        vertices = m.mesh_vert[start : start + m.mesh_vertnum[idx]]
        uid = body(
            p.createCollisionShape(p.GEOM_MESH, vertices=vertices.tolist()),
            a[:3],
            mass,
            rot=a[3:],
        )
        p.changeDynamics(uid, -1, collisionMargin=margin)
        fingers.append(uid)
    tracking = bool(extra and extra[0] == -1 and len(q) == 4060)
    if tracking:
        extra = []
    if extra and extra[0] >= 21 and len(q) == 4060:
        count = int(extra[0])
        idx = 300 + np.arange(3600) * count / 20
        idx[idx >= 2100 + 180 * (count - 20)] -= 180 * (count - 20)
        idx = np.where(idx >= 3900, 3899, idx)
        for h in range(count - 20):
            start = 2100 + 180 * h
            old = 300 + np.arange(3600) * count / 20
            take = (old >= start) & (old < start + 180)
            idx[take] = old[take] - 180 * (h + 1)
        left = idx.astype(int)
        w = (idx - left)[:, None, None]
        lo = q[left]
        hi = q[left + 1].copy()
        hi[:, :, 3:] *= np.where(
            np.sum(hi[:, :, 3:] * lo[:, :, 3:], axis=-1, keepdims=True) < 0, -1, 1
        )
        q = q.copy()
        q[300:3900] = lo * (1 - w) + hi * w
        q[300:3900, :, 3:] /= np.linalg.norm(q[300:3900, :, 3:], axis=-1, keepdims=True)
        extra = []
    track = np.zeros((len(q), 43))
    prev = angle
    total = 0.0
    q = q.copy()
    # Radial displacement relative to each original mesh contact site
    for i, g in enumerate(fingers):
        sites = q[:, i, :3] + np.array(
            [
                np.array(p.getMatrixFromQuaternion(a[3:])).reshape(3, 3) @ e.local[i]
                for a in q[:, i]
            ]
        )
        q[:, i, :2] -= (
            delta * sites[:, :2] / np.linalg.norm(sites[:, :2], axis=1)[:, None]
        )
        if extra:
            # Amplify only cyclic tangential excursion, preserving continuity at lift and hold.
            direction = sites[300:3900, :2].mean(0)
            tangent = np.array([-direction[1], direction[0]]) / np.linalg.norm(
                direction
            )
            amp = (sites[:, :2] - sites[299, :2]) @ tangent
            q[300:, i, :2] += extra[0] * amp[300:, None] * tangent
    if tracking:
        seq = np.concatenate((q[:2100], np.tile(q[1920:2100], (9, 1, 1)), q[2100:]))
        seq[1:, :, 3:] *= np.cumprod(
            np.where((seq[:-1, :, 3:] * seq[1:, :, 3:]).sum(2) < 0, -1, 1), axis=0
        )[:, :, None]
        phase = 300.0
        curr = q[300]
    for t, row in enumerate(q):
        nxt = q[min(t + 1, len(q) - 1)]
        if tracking and t >= 300:
            row = curr
            err = (t - 310) * 365 / 3600 - (track[t - 11, 41] - track[289, 41])
            phase += min(1.35, max(0.85, 1.1 + 0.022 * err)) * max(
                0, min(1, (3900 - t) / 10)
            )
            ix = int(phase)
            nxt = seq[ix] + (phase - ix) * (seq[ix + 1] - seq[ix])
            nxt[:, 3:] /= np.linalg.norm(nxt[:, 3:], axis=1, keepdims=True)
            curr = nxt
        x = track[t]
        for i, (uid, a, b) in enumerate(zip(fingers, row, nxt)):
            if not mass:
                p.resetBasePositionAndOrientation(uid, a[:3], a[3:])
                loc, rot = a[:3], a[3:]
            else:
                loc, rot = p.getBasePositionAndOrientation(uid)
            site = (
                loc
                + np.array(p.getMatrixFromQuaternion(rot)).reshape(3, 3) @ e.local[i]
            )
            x[38 + i] = np.arctan2(site[1], site[0])
            dq = np.array(p.getDifferenceQuaternion(rot, b[3:]))
            if dq[3] < 0:
                dq = -dq
            p.resetBaseVelocity(uid, (b[:3] - loc) / 0.002, dq[:3] * 1000)
        p.stepSimulation()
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
            elif c[2] in fingers:
                i = fingers.index(c[2])
                x[29 + i] += c[9]
                force = (
                    np.array(c[7]) * c[9]
                    + np.array(c[11]) * c[10]
                    + np.array(c[13]) * c[12]
                )
                dx, dy, _ = np.subtract(c[5], pos)
                x[32 + i] += dx * force[1] - dy * force[0]
        if t >= 639 and (pos[2] < 0.180 or pos[2] > 0.2 or (screen and t >= 999)):
            track = track[: t + 1]
            break
    return score(track)


def source(c, s=0):
    t = Servo()
    v = t.run(c, actor(OUT / f"pi_{s}.npz") if s else None)
    return v, t.e, paths(t.e)


def screen(params):
    p.connect(p.DIRECT)
    r = replay(e, 0, seed, q, params, True)
    p.disconnect()
    return [params, r]


if __name__ == "__main__" and sys.argv[1] == "sweep":
    seed = 24000000
    v, e, q = source((28, 0, seed, 20, "cal", "predict", "round"))
    print(v, flush=True)
    jobs = [
        (0.00001, k, b, m, z * 0.001)
        for k, b in [(0, 0), (1000, 2), (5000, 4), (15000, 8), (40000, 12)]
        for m in (0, 0.008, 0.03, 0.12)
        for z in (-0.03, 0, 0.03, 0.08, 0.15, 0.25, 0.4)
    ]
    with Pool(10) as pool:
        rows = pool.map(screen, jobs, chunksize=1)
    write(OUT / "sweep.json", rows)
    print(sum(r["min_pairs"] >= 2 and r["low_mm"] > 2 for _, r in rows))

if __name__ == "__main__" and sys.argv[1] in ("tune", "dynamic", "stroke", "tempo"):
    seed = 24000001
    v, e, q = source((28, 0, seed, 20, "cal", "predict", "round"))

    def full(params):
        p.connect(p.DIRECT)
        r = replay(e, 0, seed, q, params)
        p.disconnect()
        return [params, r]

    jobs = [
        (0.00001, k, b, 0, z * 0.001)
        for k in [350, 550, 800, 1000, 1300, 1800]
        for b in [0.3, 1, 2, 3]
        for z in [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]
    ]
    if sys.argv[1] == "dynamic":
        jobs = [
            (0.00001, k, b, m, z * 0.001)
            for k, b in [(1000, 2), (5000, 4), (15000, 8), (0, 0)]
            for m in [0.004, 0.008, 0.015, 0.025, 0.04]
            for z in [-0.04, 0, 0.04, 0.08, 0.12, 0.2]
        ]
    if sys.argv[1] == "stroke":
        jobs = [
            (0.00001, k, b, m, z * 0.001, a)
            for k, b in [(5000, 4), (15000, 8)]
            for m in [0.008, 0.015, 0.025, 0.04]
            for z in [0, 0.08, 0.12, 0.2]
            for a in [0.08, 0.12, 0.16, 0.2, 0.24]
        ]
    if sys.argv[1] == "tempo":
        jobs = [
            (0.00001, k, b, m, z * 0.001, a)
            for k, b in [(5000, 4), (15000, 8), (22000, 10)]
            for m in [0.008, 0.015, 0.025, 0.04]
            for z in [0, 0.04, 0.08, 0.12, 0.16, 0.2]
            for a in [22, 23, 24]
        ]
    with Pool(11) as pool:
        rows = pool.map(full, jobs, chunksize=1)
    write(OUT / f"{sys.argv[1]}.json", rows)
    print(sum(r["ok"] for _, r in rows))


LOCK = [0.00001, 5000, 4, 0.015, 0.00008, 22]


def paired(job):
    c, s, validation = job
    v, e, q = source(c, s)
    p.connect(p.DIRECT)
    if sys.argv[1] != "track":
        v["bullet"] = replay(e, c[1], c[2], q, LOCK, shape=c[-1])
    if sys.argv[1] == "track":
        v["bullet"] = replay(e, c[1], c[2], q, LOCK[:-1] + [-1], shape=c[-1])
    if sys.argv[1] == "extra":
        v["tracking"] = replay(e, c[1], c[2], q, LOCK[:-1] + [-1], shape=c[-1])
    if validation:
        v["standard"] = replay(e, c[1], c[2], q, LOCK[:-1])
        v["rigid"] = replay(e, c[1], c[2], q, [0.00001, 0, 0, 0, 0])
    p.disconnect()
    return v


if __name__ == "__main__" and sys.argv[1] in ("paired", "track", "extra"):
    from rx_eval import SHAPES, cases, mapping, shaped

    for d in range(25, 32):
        for j in range(5):
            mapping(d, j)
        for shape in SHAPES[1:]:
            shaped(d, shape)
    with Pool(14) as pool:
        panels = [
            (
                "check",
                0,
                [
                    (28, 0, 24300000 + i, 20, "cal", "predict", "round")
                    for i in range(40)
                ],
            ),
            ("fb", 0, cases(range(25, 32))),
            ("ppo", 11, cases(range(25, 32))),
        ]
        if sys.argv[1] == "extra":
            panels = [(str(s), s, cases(range(25, 32))) for s in (22, 33)]
        for name, s, cs in panels:
            rows = pool.map(paired, [(c, s, name == "check") for c in cs], chunksize=1)
            write(
                OUT / f"{'track' if sys.argv[1] == 'track' else 'cross'}_{name}.json",
                rows,
            )
            print(
                name,
                sum(a["ok"] for a in rows),
                sum(a["bullet"]["ok"] for a in rows),
                flush=True,
            )
