"""Fixed ORCA with three rigidly mounted passive round pads."""

import re

import mujoco as mj
import numpy as np

from cap import DIGITS, HERE, Q
from finger_turn import build, fixed_xml

OUT = HERE / "air"
PHI = np.radians([-90, 150, 30])


def vec(x):
    return " ".join(map(str, x))


def plant():
    m, t, a = build(True)
    d = mj.MjData(m)
    d.qpos[:10] = Q
    mj.mj_forward(m, d)
    # Retain stock distal links. Attach the passive tips in link coordinates.
    # Use the same fixed base MJCF as finger_turn.
    xml = fixed_xml()
    xml = xml.replace(
        'pos="0 0 .18"><body name="down"', 'pos="0 0 .194"><body name="down"'
    )
    for i, b in enumerate(DIGITS):
        dst = np.array([0.018 * np.cos(PHI[i]), 0.018 * np.sin(PHI[i]), 0.180])
        pt = d.body(b).xmat.reshape(3, 3).T @ (dst - d.body(b).xpos - [0, 0, 0.014])
        base = d.body(b).xmat.reshape(3, 3).T @ (d.geom_xpos[t[i]] - d.body(b).xpos)
        color = [".07 .8 .67", ".19 .59 1", ".70 .45 .98"][i]
        extra = f'<geom type="capsule" size=".0024" fromto="{vec(base)} {vec(pt)}" rgba="{color} 1" mass=".0002"/><geom name="pad{i}" type="sphere" size=".004" pos="{vec(pt)}" rgba="{color} 1" mass=".00025"/>'
        xml = re.sub(
            f'(<body name="{b}"[^>]*>)', lambda mat, extra=extra: mat[1] + extra, xml
        )
    xml = re.sub('<geom name="rim[^>]*/>', "", xml)
    xml = xml.replace(
        '<geom name="top"',
        '<geom name="wall" type="cylinder" size=".014 .006" rgba=".98 .42 .045 1"/><geom name="top" contype="0" conaffinity="0"',
    )
    xml = xml.replace('pos="0 0 .002" mass=".0025"', 'pos="0 0 0" mass=".0025"')
    m = mj.MjModel.from_xml_string(xml)
    m.opt.timestep = 0.002
    m.opt.impratio = 50
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    tips = [m.geom("pad" + str(i)).id for i in range(3)]
    for i in tips + [m.geom("wall").id, m.geom("stand").id]:
        m.geom_condim[i] = 6
        m.geom_margin[i] = 0
        m.geom_friction[i] = [1.2, 0.0002, 0.002]
        m.geom_solref[i] = [0.005, 1]
        m.geom_solimp[i] = [0.93, 0.99, 0.001, 0.5, 2]
    m.actuator_gainprm[:, 0] = 80
    m.actuator_biasprm[:, 1:3] = [-80, -0.48]
    return m, tips, a


def ik(m, t, angles, rad, z, xy=(0, 0)):
    d = mj.MjData(m)
    d.qpos[:10] = Q
    a = PHI + angles
    xyz = np.column_stack((np.cos(a) * rad, np.sin(a) * rad, np.broadcast_to(z, (3,))))
    xyz[:, :2] += xy
    J = np.zeros((9, m.nv))
    for _ in range(6):
        mj.mj_forward(m, d)
        for i, g in enumerate(t):
            mj.mj_jacGeom(m, d, J[3 * i : 3 * i + 3], None, g)
        j = J[:, :10]
        d.qpos[:10] += j.T @ np.linalg.solve(
            j @ j.T + 1.0e-6 * np.eye(9), (xyz - d.geom_xpos[t]).ravel()
        )
    return d.qpos[:10].copy()


def trajectory(
    m,
    t,
    distance=0.317,
    pressure=0.00016,
    gap=0.0011,
    h=0.006,
    n=180,
    rise=0.001,
    xy=(0, 0),
):
    def step(p):
        s = (p + np.arange(3) / 3) % 1
        u = np.clip((s - 0.72) / 0.22, 0, 1)
        theta = distance * (s - u * u * (3 - 2 * u) - 0.33)
        free = np.minimum(
            np.clip((s - 0.665) / 0.08, 0, 1), np.clip((1 - s) / 0.08, 0, 1)
        )
        return theta, 0.018 - pressure + free * (gap + pressure)

    def q(p, lift=1, open_=0):
        ang, r = step(p)
        return ik(
            m,
            t,
            ang,
            r + open_,
            0.180 + h * lift + rise * ang / distance,
            np.asarray(xy) * (1 - lift),
        )

    nodes = (
        [(0, q(0, 0, 0.001)), (55, q(0, 0)), (90, q(0, 0))]
        + [(90 + 20 * i, q(0, i / 8)) for i in range(1, 9)]
        + [(300, q(0))]
    )
    loop = [(round(i * n / 60), q(i / 60)) for i in range(61)]
    from finger_turn import track

    return track(nodes), track(loop)


class Engine:
    def __init__(self):
        self.m, self.t, self.a = plant()
        m = self.m
        assert (
            m.body("right_R-Carpals_8d1f1041").weldid[0] == 0
            and m.neq == 0
            and m.nu == 16
        )
        assert (
            m.jnt_type[-1] == mj.mjtJoint.mjJNT_FREE
            and (m.actuator_trnid[:, 0] < 16).all()
        )
        self.d = mj.MjData(m)
        self.lid = m.body("lid").id
        self.tray = m.geom("stand").id
        self.f = np.zeros(6)
        self.J = np.zeros((3, m.nv))
        self.pre, self.loop = trajectory(m, self.t)
        self.shifts = np.array(
            [
                trajectory(m, self.t, xy=offset)[0] - self.pre
                for offset in ((0.00045, 0), (0, 0.00045))
            ]
        )
        self.rise = trajectory(m, self.t, rise=0.00138)[1] - self.loop
        self.arc = trajectory(m, self.t, distance=0.333)[1] - self.loop
        self.pairs = []
        for i in range(180):
            s = (i / 180 + np.arange(3) / 3) % 1
            k = np.argmax(s)
            self.pairs.append(
                (
                    self.t[(k + 1) % 3],
                    self.t[(k + 2) % 3],
                    np.clip((s[k] - 0.66) / 0.04, 0, 1),
                )
            )
        self.x = np.empty((3340, 43))

    def advance(self, path, pinch=None):
        m, d, t, a, J = self.m, self.d, self.t, self.a, self.J
        for i, q in enumerate(path):
            target = q + d.qfrc_bias[:10] / 80
            if pinch is not None:
                g, h, scale = self.pairs[i]
                diff = d.geom_xpos[h] - d.geom_xpos[g]
                diff *= scale * pinch / (80 * np.linalg.norm(diff))
                mj.mj_jacGeom(m, d, J, None, g)
                target += diff @ J[:, :10]
                mj.mj_jacGeom(m, d, J, None, h)
                target -= diff @ J[:, :10]
            d.ctrl[a[:10]] = target
            mj.mj_step(m, d)
            row = self.x[self.i]
            self.i += 1
            row[:23] = d.qpos
            row[23:29] = d.qvel[-6:]
            row[29:] = 0
            for k, c in enumerate(d.contact):
                g, h = c.geom
                if m.geom_bodyid[g] == self.lid:
                    g, sign = h, -1
                elif m.geom_bodyid[h] == self.lid:
                    sign = 1
                else:
                    continue
                f = self.f
                mj.mj_contactForce(m, d, k, f)
                if g == self.tray:
                    row[35] += f[0]
                    row[36] += 1
                elif g in t:
                    j = t.index(g)
                    row[29 + j] += f[0]
                    force = sign * (f[:3] @ c.frame.reshape(3, 3))
                    dx, dy, _ = c.pos - d.xipos[self.lid]
                    row[32 + j] += (
                        dx * force[1] - dy * force[0] + sign * f[3] * c.frame[2]
                    )
                else:
                    row[37] += 1
            row[38:41] = np.arctan2(d.geom_xpos[t, 1], d.geom_xpos[t, 0])
            w, x, y, z = d.qpos[19:23]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self.angle += (yaw - self.prev + np.pi) % (2 * np.pi) - np.pi
            self.prev = yaw
            row[41] = np.degrees(self.angle)
            row[42] = 1 - 2 * (x * x + y * y)

    def reset(self, seed, jitter=0.00045, error=0.0):
        rng = np.random.default_rng(seed)
        d = self.d
        mj.mj_resetData(self.m, d)
        self.i = self.turn = 0
        self.angle = 0.0
        self.prev = rng.uniform(-np.pi, np.pi) if seed else 0.0
        d.qpos[19:23] = [np.cos(self.prev / 2), 0, 0, np.sin(self.prev / 2)]
        d.qpos[16:18] = rng.uniform(-jitter, jitter, 2) if seed else 0.0
        sensed = d.qpos[16:18] + rng.uniform(-error, error, 2)
        pre = self.pre + np.einsum("i,ijk->jk", sensed / 0.00045, self.shifts)
        d.qpos[:10] = pre[0]
        mj.mj_forward(self.m, d)
        self.advance(pre)
        self.start = self.x[299, 41]
        return self.obs()

    def obs(self):
        r = self.x[self.i - 1]
        return np.clip(
            [
                self.turn / 16,
                (r[18] - 0.186) * 500,
                (r[41] - self.start - self.turn * 22.8) / 5,
                r[16] * 2000,
                r[17] * 2000,
                r[20] * 10,
                r[21] * 10,
                *r[29:32],
            ],
            -3,
            3,
        ).astype(np.float32)

    def step(self, action):
        z, f, a = np.clip(action, -1.0, 1.0)
        self.advance(self.loop + self.rise * z + self.arc * a, 3 + f)
        self.turn += 1
        x = self.x[self.i - 180 : self.i]
        obs = self.obs()
        fail = bool(
            x[:, 36:38].any()
            or x[:, 18].min() < 0.182
            or x[:, 42].min() < 0.97
            or x[:, 18].max() > 0.191
        )
        done = fail or self.turn == 16
        reward = (
            1.0
            - 0.55 * abs(obs[1])
            - 0.48 * abs(obs[2])
            - 0.08 * (obs[5] ** 2 + obs[6] ** 2)
        )
        if fail:
            reward -= 8
        if done:
            self.advance(np.tile(self.loop[0], (160, 1)))
            self.result = score(self.x[: self.i])
            reward += 8 * self.result["ok"] - min(4, abs(self.result["spin"] - 365) / 5)
        return obs, float(reward), done


def score(x):
    a = x[300:, 41] - x[299, 41]
    spin = float(a[-1])
    rot = x[300:3180]
    contact = rot[:, 29:32] > 0.001
    # Each release must involve a real backward sweep while two other pads are loaded.
    events = []
    for j in range(3):
        changes = np.diff(np.r_[0, (rot[:, 29 + j] < 1e-6).astype(int), 0])
        for start, stop in zip(np.where(changes == 1)[0], np.where(changes == -1)[0]):
            if (
                start > 0
                and stop < len(rot)
                and stop - start >= 10
                and rot[start, 38 + j] - rot[stop - 1, 38 + j] > 0.10
                and (contact[start:stop].sum(1) == 2).all()
            ):
                events.append((start, j))
    order = [j for _, j in sorted(events)]
    count = np.bincount(order, minlength=3)
    alternate = len(order) >= 3 and all(
        len(set(order[k : k + 3])) == 3 for k in range(len(order) - 2)
    )
    work = (
        np.diff(x[299 : 300 + len(rot), 41])[:, None] * np.pi / 180 * rot[:, 32:35]
    ).clip(min=0).sum(0) * 1000
    tail = x[-100:]
    off = np.flatnonzero(np.diff((x[:300, 36] > 0).astype(int)) == -1)
    launch = int(off[0] + 1) if len(off) else 0
    clear = bool(launch and not x[launch:, 36].any())
    back = float(np.max(np.maximum.accumulate(a) - a))
    speed = float(np.linalg.norm(tail[:, 26:29], axis=1).max())
    slip = float(np.linalg.norm(tail[:, 23:26], axis=1).max())
    min_z = float(x[300:, 18].min())
    ok = (
        len(x) == 3340
        and clear
        and not x[:, 37].any()
        and min_z > 0.182
        and x[300:, 42].min() > 0.97
        and 360 <= spin <= 370
        and speed < 0.1
        and slip < 0.003
        and count.min() >= 15
        and alternate
        and back < 1
        and work.min() > 0.05
        and x[:, 29:32].max() < 6
        and (x[launch:, 29:32] > 0.001).sum(1).min() >= 2
    )
    return {
        "ok": bool(ok),
        "spin": spin,
        "clear": clear,
        "launch": launch,
        "back": back,
        "speed": speed,
        "slip": slip,
        "low_mm": (min_z - 0.18) * 1000,
        "positive_mJ": work.tolist(),
        "alternate": alternate,
        "min_pairs": int(contact.sum(1).min()),
        "swaps": count.tolist(),
        "peak": float(x[:, 29:32].max()),
        "other": int(x[:, 37].sum()),
    }
