"""Three-digit ORCA pinch. Only the hand mount and finger servos receive commands."""

from pathlib import Path
import numpy as np
import mujoco as mj
import json, os

HERE = Path(__file__).resolve().parent
FLAT = os.getenv("CAP_STAND", "flat") == "flat"
DIR = HERE / "cap_flip" / ("flat" if FLAT else "post")
DIGITS = (
    "right_T-DP_b7429e50",
    "right_I-FingerTipAssembly_ec49c16c",
    "right_M-FingerTipAssembly_34afb748",
)
CENTER = np.array([-0.014, 0.078, 0.053])
HOME = np.array([0.07863, 0.0014424, 0.1998]) + CENTER


def scene(flat=False):
    root = HERE / "assets/orca_v2"
    xml = (root / "scene_right.xml").read_text()

    mount = f"""<body name="stage" pos="0 0 .18">
 <joint name="lift" type="slide" axis="0 0 1" range="-.03 .26" armature="1" margin="0"/>
 <joint name="track_x" type="slide" axis="1 0 0" range="-.02 .02" armature="1" margin="0"/>
 <joint name="track_y" type="slide" axis="0 1 0" range="-.02 .02" armature="1" margin="0"/>
 <joint name="turn" axis="0 0 1" range="-.1 7" armature=".012" margin="0"/>
 <joint name="flip" axis="0 1 0" range="-.1 3.4" armature=".012" margin="0"/>
 <body name="down" quat=".70710678 -.70710678 0 0" pos="{-HOME[0]} {-HOME[2]} {HOME[1]}">
 <body name="right_mount" """
    xml = xml.replace('<body name="right_mount" ', mount)
    rim = ""
    for i in range(24):
        a = i * np.pi / 12
        color = ".98 .41 .07" if i not in (0, 1) else ".05 .15 .26"
        rim += f'<geom name="rim{i}" type="box" pos="{0.0132 * np.cos(a)} {0.0132 * np.sin(a)} -.0007" euler="0 0 {a}" size=".0008 .00174 .0053" rgba="{color} 1"/>'
    result = xml.replace(
        "</worldbody>",
        f"""</body></body>
 <geom name="stand" type="cylinder" pos="0 0 .0923" size=".005 .0923" rgba=".12 .43 .49 1"/>
 <geom name="base" type="cylinder" pos="0 0 .005" size=".068 .005" rgba=".08 .18 .28 1"/>
 <body name="lid" pos="0 0 .1801">
 <freejoint name="free_lid"/>
 <inertial pos="0 0 .002" mass=".0025" diaginertia="2.5e-7 2.5e-7 3.7e-7"/>
 <geom name="top" type="cylinder" size=".014 .0007" pos="0 0 .0053" rgba=".98 .47 .08 1"/>
 {rim}
 <site name="outer" type="box" size=".005 .001 .0001" pos=".006 0 .0061" rgba=".05 .15 .26 1"/>
 <site name="inner" type="box" size=".005 .001 .0001" pos=".006 0 .0045" rgba=".05 .15 .26 1"/>
 </body>
 </worldbody>
 <actuator>
 <position joint="lift" name="elevate" kp="18000" kv="320" ctrlrange="-.03 .26" forcerange="-120 120"/>
 <position joint="track_x" name="center_x" kp="26000" kv="360" ctrlrange="-.02 .02" forcerange="-120 120"/>
 <position joint="track_y" name="center_y" kp="26000" kv="360" ctrlrange="-.02 .02" forcerange="-120 120"/>
 <position joint="turn" name="yaw" kp="450" kv="7" ctrlrange="-.1 7" forcerange="-30 30"/>
 <position joint="flip" name="roll" kp="450" kv="7" ctrlrange="-.1 3.4" forcerange="-30 30"/>
 </actuator>""",
    )
    return (
        result.replace(".0923", ".087").replace(".005 .087", ".024 .087")
        if flat
        else result
    )


class Plant:
    def __init__(self, file=None):
        file = file or ("scene_cap_flat.xml" if FLAT else "scene_tripod.xml")
        path = HERE / "assets/orca_v2" / file
        if not path.exists():
            raise FileNotFoundError(
                "Run python scripts/fetch_assets.py and python cap.py first"
            )
        m = self.m = mj.MjModel.from_xml_path(str(path))
        m.opt.timestep = 0.002
        m.opt.impratio = 30
        m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        self.d = mj.MjData(m)
        self.obj = m.body("lid").id
        self.tips = [
            next(
                i
                for i in range(m.ngeom)
                if m.geom_bodyid[i] == m.body(n).id and m.geom_contype[i]
            )
            for n in DIGITS
        ]
        self.geoms = set(np.flatnonzero(m.geom_bodyid == self.obj))
        self.stand = m.geom("stand").id
        self.a = np.array(
            [
                m.actuator(i).id
                for i in ("elevate", "center_x", "center_y", "yaw", "roll")
            ]
        )
        self.act = np.array(
            [
                next(j for j in range(m.nu) if m.actuator_trnid[j, 0] == i)
                for i in range(6, 22)
            ]
        )
        for i in list(self.geoms) + self.tips + [self.stand]:
            m.geom_condim[i] = 4
            m.geom_margin[i] = 0
            m.geom_friction[i] = [1.2, 0.0002, 0.00001]
            m.geom_solref[i] = [0.005, 1]
            m.geom_solimp[i] = [0.93, 0.99, 0.001, 0.5, 2]
        m.actuator_gainprm[0, 0] = 60
        m.actuator_biasprm[0, 1:3] = [-60, -3]
        m.actuator_gainprm[self.act, 0] = 12
        m.actuator_biasprm[self.act, 1:3] = [-12, -0.5]


Q = np.array([-0.004, -0.005, 0.37, 0.843, 0.062, 1.128, 0.114, 0.012, 1.127, 0.379])
CLOSE = np.array([0.33, 0.5, 0.2, 0, -0.22, 1, 0.45, 0.28, 1, 0.44])


def ramp(u):
    u = min(max(0, u), 1)
    return u * u * (3 - 2 * u)


def observe(p):
    d = p.d
    m = p.m
    forces = np.zeros(3)
    f = np.zeros(6)
    stand = other = False
    for k, (a, b) in enumerate(d.contact.geom):
        if a not in p.geoms and b not in p.geoms:
            continue
        g = b if a in p.geoms else a
        mj.mj_contactForce(m, d, k, f)
        if g in p.tips:
            forces[p.tips.index(g)] += f[0]
        elif g == p.stand:
            stand = True
        else:
            other = True
    return forces, stand, other


import gymnasium as gym


class Cap(gym.Env):
    def __init__(self, noise=None, align=True, feedback=True, trace=False):
        self.p = Plant()
        self.lead = 0.024 if FLAT and os.getenv("CAP_TUNE", "1") == "1" else 0.0
        self.zshift = 0.0005 if self.lead else 0.0
        self.noise = noise
        self.align = align
        self.feedback = feedback
        self.trace = trace
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (12,), dtype=np.float32)
        self.frames = self.episodes = self.wins = 0
        self.render_cb = None

    def obs(self):
        return np.clip(
            np.array(
                [
                    self.i / 1500,
                    *self.filt,
                    self.spin / 6.28,
                    self.p.d.xmat[self.p.obj, 8],
                    *self.adjust * 100,
                    self.slip * 1000,
                    *self.target * 100,
                ],
                np.float32,
            ),
            -10,
            10,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        p = self.p
        m, d = p.m, p.d
        mj.mj_resetData(m, d)
        scale = self.noise if self.noise is not None else self.np_random.uniform(0, 2.5)
        self.seed_id = seed
        self.offset = self.np_random.normal(size=2) * 0.0012 * scale
        d.qpos[-7:-5] += self.offset
        d.qpos[0] = 0.018
        d.qpos[6:16] = Q - CLOSE * 0.075
        d.ctrl[p.act[:10]] = d.qpos[6:16]
        d.ctrl[p.a[0]] = 0.018
        mj.mj_forward(m, d)
        self.target = (
            (d.xpos[p.obj, :2] + self.np_random.normal(size=2) * 0.00012)
            if self.align
            else np.zeros(2)
        )
        self.i = self.stable = self.total = self.spin = self.slip = self.peak = (
            self.height
        ) = 0
        self.filt = np.zeros(3)
        self.low = np.full(3, np.inf)
        self.adjust = np.zeros(3)
        self.support = False
        self.grasp = False
        self.lift = False
        self.flip = False
        self.bad = False
        self.gaps = np.zeros(3, int)
        self.max_tilt = 0
        self.trace_rows = []
        self.start = None
        self.last = None
        self.speed = 0.0
        self.pre = False
        return self.obs(), {}

    def step(self, action):
        p = self.p
        m, d = p.m, p.d
        a = np.clip(action, -1, 1)
        rew = 0
        for _ in range(250):
            i = self.i
            t = i * 0.002
            closing = ramp((t - 0.14) / 0.19)
            target = 0.014 + 0.002 * a[:3] + self.adjust
            q = Q + CLOSE * (-0.075 + np.repeat((target + 0.075) * closing, [4, 3, 3]))
            q[:4] += CLOSE[:4] * (
                (0.075 + target[0]) * (ramp((t - 0.14 + self.lead) / 0.19) - closing)
            )
            d.ctrl[p.act[:10]] = q + d.qfrc_bias[6:16] / 12
            d.ctrl[0] = d.qfrc_bias[5] / 60
            h = 0.018 * (1 - ramp(t / 0.15)) + 0.18 * ramp((t - 0.38) / 0.43)
            # Trim the final yaw target from actual cap rotation, never from mount rotation alone.
            yaw = 6.35 * ramp((t - 1.53) / 1.18)
            if t > 2.45 and self.feedback:
                yaw += (
                    np.clip(d.qpos[3] - self.spin, -0.09, 0.09)
                    * ramp((t - 2.45) / 0.22)
                    + a[3] * 0.018
                )
            h += self.zshift * ramp(t / 0.16)
            d.ctrl[p.a] = np.array(
                [
                    h,
                    *(self.target * ramp(t / 0.11)),
                    yaw,
                    np.pi * ramp((t - 0.82) / 0.65),
                ]
            ) + d.qfrc_bias[:5] / np.array([18000, 26000, 26000, 450, 450])
            mj.mj_step(m, d)
            f, stand, other = observe(p)
            pos = d.xpos[p.obj]
            z = d.xmat[p.obj, 8]
            rot = d.xmat[1].reshape(3, 3)
            local = rot.T @ (pos - d.xpos[1])
            self.filt = 0.85 * self.filt + 0.15 * f
            self.peak = max(self.peak, -min(d.contact.dist, default=0) * 1000)
            if i == 50:
                self.support = bool(stand and not f.any())
            if 150 <= i < 190 and stand and min(f) > 0.01:
                self.grasp = True
            if i == 190:
                self.start = local.copy()
            if i >= 190:
                self.slip = float(np.linalg.norm(local - self.start))
                if self.feedback and i % 10 == 0:
                    desired = np.array([1.55, 0.86, 0.97]) + min(0.35, 100 * self.slip)
                    self.adjust = np.clip(
                        0.93 * self.adjust + 0.00055 * (desired - self.filt),
                        -0.0035,
                        0.0035,
                    )
                self.low = np.minimum(self.low, f)
                self.gaps += f < 0.01
                self.lift |= bool(not stand and pos[2] > 0.25)
                self.bad |= bool((self.lift and stand) or other or self.slip > 0.01)
                self.height = max(self.height, pos[2] - 0.18)
            self.bad |= bool(other or self.peak > 2 or not np.isfinite(d.qpos).all())
            if i == 765:
                self.flip = bool(self.lift and z < -np.cos(np.deg2rad(10)))
            if i >= 765:
                if self.last is not None:
                    rv = np.zeros(3)
                    mj.mju_subQuat(rv, d.xquat[p.obj], self.last)
                    self.spin -= rv[2]
                self.last = d.xquat[p.obj].copy()
                self.max_tilt = max(
                    self.max_tilt, float(np.degrees(np.arccos(np.clip(-z, -1, 1))))
                )
            self.speed = float(np.linalg.norm(d.qvel[-3:]))
            steady = (
                self.spin >= 2 * np.pi
                and self.speed < 0.5
                and np.linalg.norm(d.qvel[-6:-3]) < 0.02
                and z < -0.985
            )
            self.stable = self.stable + 1 if steady else 0
            self.i += 1
            if self.i % 10 == 0:
                self.frames += 1
                rew += (
                    0.04 * (min(f) > 0.01)
                    - 0.006 * min(self.slip * 1000, 10)
                    - 0.002 * max(0, max(f) - 2.0)
                )
                if self.trace:
                    self.trace_rows.append(
                        dict(
                            ms=self.i * 2,
                            forces=f.tolist(),
                            height_mm=float(pos[2] * 1000 - 180),
                            normal_z=float(z),
                            spin_deg=float(np.degrees(self.spin)),
                            slip_mm=self.slip * 1000,
                            stand=stand,
                            speed=self.speed,
                        )
                    )
                if self.render_cb:
                    self.render_cb(self)
        done = self.i >= 1500
        if done:
            ok = bool(
                self.support
                and self.grasp
                and self.flip
                and self.max_tilt <= 12
                and not self.bad
                and not self.gaps.any()
                and self.stable >= 50
            )
            rew += (
                12 * ok
                + 2 * self.flip
                + 2 * self.lift
                - 2 * self.bad
                - 2 * int(self.gaps.any())
            )
            self.episodes += 1
            self.wins += int(ok)
            assert not d.qfrc_applied.any() and not d.xfrc_applied.any()
            self.result = dict(
                seed=self.seed_id,
                ok=ok,
                xy_mm=(self.offset * 1000).tolist(),
                on_stand=self.support,
                grasp=self.grasp,
                lift=self.lift,
                flip=self.flip,
                tilt=self.max_tilt,
                turn=float(np.degrees(self.spin)),
                stable_ms=self.stable * 2,
                peak_mm=float(self.peak),
                low_N=self.low.tolist(),
                gaps=self.gaps.tolist(),
                bad=self.bad,
                height_mm=float(self.height * 1000),
            )
        self.total += float(rew)
        return self.obs(), float(rew), done, False, {}


def episode(task, seed, actor):
    obs, _ = task.reset(seed=seed)
    for _ in range(6):
        obs, *_ = task.step(actor(obs))
    return task.result


if __name__ == "__main__":
    from screw import screw_xml

    assets = HERE / "assets/orca_v2"
    for filename, body in [
        ("scene_tripod.xml", scene()),
        ("scene_cap_flat.xml", scene(True)),
        ("scene_screw.xml", screw_xml()),
    ]:
        (assets / filename).write_text(body, encoding="utf8")
