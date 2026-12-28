"""Bare ORCA v2: direct mesh contact on three unmodified distal links."""

import re

import mujoco as mj
import numpy as np

from cap import DIGITS, HERE
from finger_turn import fixed_xml, track

OUT = HERE / "bare_turn"


def plant(offset=None, radius=0.014, profile=None):
    if offset is None:
        offset = OFFSET
    xml = fixed_xml()
    xml = re.sub('<geom name="rim[^>]*/>', "", xml)
    xml = xml.replace(
        '<geom name="top"',
        '<geom name="wall" type="cylinder" size=".014 .006" rgba=".98 .42 .045 1"/><geom name="top" contype="0" conaffinity="0"',
    )
    xml = xml.replace('pos="0 0 .002" mass=".0025"', 'pos="0 0 0" mass=".0025"')
    if radius != 0.014:
        xml = xml.replace('size=".014 .006"', f'size="{radius} .006"').replace(
            'size=".014 .0007"', f'size="{radius} .0007"'
        )
    if profile is not None:
        vertices = " ".join(
            f"{radius * x} {radius * y} {z}"
            for x, y in profile
            for z in (-0.006, 0.006)
        )
        xml = xml.replace(
            "<asset>",
            f'<asset><mesh name="profile" scale="1 1 1" vertex="{vertices}"/>',
            1,
        )
        xml = re.sub(
            '<geom name="wall" type="cylinder" size="[^"]+"',
            '<geom name="wall" type="mesh" mesh="profile"',
            xml,
        )
        assert 'mesh name="profile"' in xml
    m = mj.MjModel.from_xml_string(xml)
    m.body("stage").pos[:] += offset
    m.geom("stand").size[0] = 0.009
    # The original collision meshes, with a torsional/rolling contact model.
    m.opt.timestep = 0.002
    m.opt.impratio = 50
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    tips = [
        next(
            i
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == m.body(n).id and m.geom_contype[i]
        )
        for n in DIGITS
    ]
    a = np.argsort(m.actuator_trnid[:, 0])
    for i in tips + [m.geom("wall").id, m.geom("stand").id]:
        m.geom_condim[i] = 6
        m.geom_margin[i] = 0
        m.geom_friction[i] = [1.2, 0.0002, 0.0045]
        m.geom_solref[i] = [0.005, 1]
        m.geom_solimp[i] = [0.93, 0.99, 0.001, 0.5, 2]
    m.actuator_gainprm[:, 0] = 80
    m.actuator_biasprm[:, 1:3] = [-80, -0.48]
    return m, tips, a


def pos(m, t, q):
    d = mj.MjData(m)
    d.qpos[:10] = q
    mj.mj_forward(m, d)
    return d


def measure(m, t, d):
    f = np.zeros((3, 6))
    dist = np.array(
        [
            mj.mj_geomDistance(m, d, g, m.geom("wall").id, 0.1, f[i])
            for i, g in enumerate(t)
        ]
    )
    return dist, f


# Constant fixture offset and seed pose found by fitting three opposing rim contacts.
OFFSET = [0.00297022, 0.01105339, -0.00378371]
GRASP = np.array(
    [
        -0.277372,
        -0.097559,
        0.539124,
        1.200191,
        0.3055,
        0.98172,
        0.66414,
        -0.13908,
        1.22732,
        0.66832,
    ]
)


def contact(m, t, d):
    dist, f = measure(m, t, d)
    return dist, f[:, :3]


def walk(m, t, d, z, xy, dr, slide, up, base=None):
    # Offline IK scratch data only: the simulated lid is never commanded.
    d.qpos[16:19] = [xy[0], xy[1], 0.180 + z]
    mj.mj_forward(m, d)
    dist, p = contact(m, t, d)
    J = np.zeros((9, m.nv))
    for j, g in enumerate(t):
        mj.mj_jac(m, d, J[3 * j : 3 * j + 3], None, p[j], m.geom_bodyid[g])
    j = J[:, :10]
    radial = p[:, :2] - xy
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    v = np.zeros((3, 3))
    v[:, :2] = (
        radial * (dr - dist)[:, None]
        + radial[:, ::-1] * [-1, 1] * np.broadcast_to(slide, (3,))[:, None]
    )
    v[:, 2] = up
    if base is not None:
        v[:, :2] += base
    d.qpos[:10] += j.T @ np.linalg.solve(j @ j.T + np.eye(9) * 0.0000001, v.ravel())
    return d.qpos[:10].copy()


def targets(m, t, d, z, xy, r, s, h):
    q = d.qpos[:10].copy()
    for _ in range(6):
        walk(m, t, d, z, xy, r, s / 6, h / 6)
    out = d.qpos[:10].copy()
    d.qpos[:10] = q
    return out


def trajectory(
    m,
    t,
    distance=0.32,
    pressure=0.00023,
    gap=0.0010,
    h=0.006,
    rise=0.0,
    xy=(0, 0),
    descent=0.0008,
):
    d = pos(m, t, GRASP)

    def params(p, opening=0):
        s = (p + np.arange(3) / 3) % 1
        u = np.clip((s - 0.765) / 0.14, 0, 1)
        phase = s - u * u * (3 - 2 * u) - 0.33
        free = np.minimum(
            np.clip((s - 0.71) / 0.055, 0, 1), np.clip((0.94 - s) / 0.05, 0, 1)
        )
        return (
            -pressure + free * (gap + pressure) + opening,
            phase * m.geom("wall").size[0] * distance,
            phase * rise,
        )

    xy = np.array(xy)
    for _ in range(5):
        walk(m, t, d, 0, xy, np.zeros(3), 0, 0, xy if _ == 0 else None)
    op, slide, dz = params(0, 0.001)
    nodes = [
        (0, targets(m, t, d, 0, xy, op, slide, dz + descent)),
        (55, targets(m, t, d, 0, xy, *params(0))),
    ]
    nodes.append((90, nodes[-1][1]))
    for i in range(1, 17):
        walk(
            m,
            t,
            d,
            h * (i - 1) / 16,
            xy * (17 - i) / 16,
            np.zeros(3),
            0,
            h / 16,
            -xy / 16,
        )
        if i % 2 == 0:
            nodes.append(
                (
                    90 + 10 * i,
                    targets(m, t, d, h * i / 16, xy * (16 - i) / 16, *params(0)),
                )
            )
    loop = [
        (i * 3, targets(m, t, d, h, np.zeros(2), *params(i / 60))) for i in range(61)
    ]
    nodes.append((300, loop[0][1]))
    return track(nodes), track(loop)


class Engine:
    def __init__(self, descent=0.0008, *, factory=plant, planner=trajectory):
        self.m, self.t, self.a = factory()
        self.pinch_gain = 4.5
        self.brake_steps = 32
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
        self.pre, self.loop = planner(m, self.t, descent=descent)
        self.shifts = np.array(
            [
                planner(m, self.t, xy=offset, descent=descent)[0] - self.pre
                for offset in ((0.00045, 0), (0, 0.00045))
            ]
        )
        self.rise = trajectory(m, self.t, rise=0.00005)[1] - self.loop
        self.arc = trajectory(m, self.t, distance=0.326)[1] - self.loop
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
        # Track a fixed material point on each distal mesh, not a moving closest point.
        tmp = pos(m, self.t, trajectory(m, self.t, distance=0.317, rise=0.001)[1][0])
        tmp.qpos[18] = 0.186
        mj.mj_forward(m, tmp)
        points = contact(m, self.t, tmp)[1]
        self.local = np.einsum(
            "ijk,ij->ik",
            tmp.geom_xmat[self.t].reshape(3, 3, 3),
            points - tmp.geom_xpos[self.t],
        )
        self.command = np.empty((4060, 10))
        self.fixed = None
        self.x = np.empty((4060, 43))

    def advance(self, path, pinch=None):
        m, d, t, a, J = self.m, self.d, self.t, self.a, self.J
        monitor = getattr(self, "monitor", None)
        adjust = getattr(self, "adjust", None)
        for i, q in enumerate(path):
            if adjust is not None:
                q = adjust(self, i, q)
            target = q + d.qfrc_bias[:10] / 80
            sites = d.geom_xpos[t] + np.einsum(
                "ijk,ik->ij", d.geom_xmat[t].reshape(3, 3, 3), self.local
            )
            if pinch is not None:
                g, h, scale = self.pairs[i]
                diff = sites[t.index(h)] - sites[t.index(g)]
                diff *= scale * pinch / (80 * np.linalg.norm(diff))
                mj.mj_jac(m, d, J, None, sites[t.index(g)], m.geom_bodyid[g])
                target += diff @ J[:, :10]
                mj.mj_jac(m, d, J, None, sites[t.index(h)], m.geom_bodyid[h])
                target -= diff @ J[:, :10]
            if self.fixed is not None:
                target = self.fixed[self.i]
            self.command[self.i] = target
            if getattr(self, "backend", None) is not None:
                self.backend(self, target)
                continue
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
                        dx * force[1]
                        - dy * force[0]
                        + sign * (f[3:] @ c.frame.reshape(3, 3))[2]
                    )
                else:
                    row[37] += 1
            row[38:41] = np.arctan2(sites[:, 1], sites[:, 0])
            w, x, y, z = d.qpos[19:23]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self.angle += (yaw - self.prev + np.pi) % (2 * np.pi) - np.pi
            self.prev = yaw
            row[41] = np.degrees(self.angle)
            row[42] = 1 - 2 * (x * x + y * y)
            if monitor is not None:
                monitor(self.i, row)

    def reset(self, seed, jitter=0.00045, error=0.0):
        rng = np.random.default_rng(seed)
        d = self.d
        mj.mj_resetData(self.m, d)
        self.i = self.turn = 0
        self.angle = 0.0
        self.prev = rng.uniform(-np.pi, np.pi) if seed else 0.0
        d.qpos[19:23] = [np.cos(self.prev / 2), 0, 0, np.sin(self.prev / 2)]
        d.qpos[16:18] = rng.uniform(-jitter, jitter, 2) if seed else 0.0
        self.error = rng.uniform(-error, error, 2)
        sensed = d.qpos[16:18] + self.error
        pre = self.pre + np.einsum("i,ijk->jk", sensed / 0.00045, self.shifts)
        d.qpos[:10] = pre[0] if self.fixed is None else self.pre[0]
        mj.mj_forward(self.m, d)
        self.advance(pre)
        self.start = self.x[299, 41]
        return self.obs()

    def obs(self):
        r = self.x[self.i - 1]
        return np.clip(
            [
                self.turn / 20,
                (r[18] - 0.186) * 500,
                (r[41] - self.start - self.turn * 18.25) / 5,
                (r[16] + self.error[0]) * 2000,
                (r[17] + self.error[1]) * 2000,
                r[20] * 10,
                r[21] * 10,
                *r[29:32],
            ],
            -3,
            3,
        ).astype(np.float32)

    def step(self, action):
        z, f, a = np.clip(action, -1.0, 1.0)
        self.advance(
            self.loop + self.rise * z + self.arc * a, self.pinch_gain + 0.35 * f
        )
        self.turn += 1
        x = self.x[self.i - 180 : self.i]
        obs = self.obs()
        fail = bool(
            x[:, 36:38].any()
            or x[:, 18].min() < 0.182
            or x[:, 42].min() < 0.97
            or x[:, 18].max() > 0.191
        )
        done = fail or self.turn == 20
        reward = (
            1.0
            - 0.55 * abs(obs[1])
            - 0.48 * abs(obs[2])
            - 0.08 * (obs[5] ** 2 + obs[6] ** 2)
        )
        if fail:
            reward -= 8
        if done:
            w = np.clip(np.arange(160) / self.brake_steps, 0, 1)[:, None]
            index = getattr(self, "hold_index", 6)
            if getattr(self, "smooth", False):
                w = w * w * (3 - 2 * w)
            self.advance((1 - w) * self.loop[-1] + w * self.loop[index])
            self.result = score(self.x[: self.i])
            reward += 8 * self.result["ok"] - min(4, abs(self.result["spin"] - 365) / 5)
        return obs, float(reward), done


def score(x):
    a = x[300:, 41] - x[299, 41]
    spin = float(a[-1])
    rot = x[300:3900]
    contact = rot[:, 29:32] > 0.001
    # Each release must involve a real backward sweep while two other fingertips are loaded.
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
        len(x) == 4060
        and clear
        and not x[:, 37].any()
        and min_z > 0.182
        and x[300:, 42].min() > 0.97
        and 360 <= spin <= 370
        and speed < 0.1
        and slip < 0.003
        and count.min() >= 19
        and alternate
        and back < 1
        and np.min(rot[50:, 41] - rot[:-50, 41]) > 0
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
        "min_pairs": int((x[launch:, 29:32] > 0.001).sum(1).min()),
        "progress": float(np.min(rot[50:, 41] - rot[:-50, 41])),
        "upright": float(x[300:, 42].min()),
        "steps": len(x),
        "swaps": count.tolist(),
        "peak": float(x[:, 29:32].max()),
        "other": int(x[:, 37].sum()),
    }
