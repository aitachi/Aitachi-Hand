"""A hand-tightened M10 x 1.5 thumb screw in an ideal threaded guide."""

from cap import Plant, Q, CLOSE, ramp, observe, scene, HERE, mj, np, gym, json

DIR = HERE / "thumb_screw"
PITCH = 0.0015


def screw_xml():
    s = scene().replace("-.1 7", "-7 7")
    start = s.index('<geom name="stand"')
    end = s.index('<geom name="top"')
    s = (
        s[:start]
        + """<geom name="stand" type="box" pos="0 0 .073" size=".04 .04 .073" rgba=".1 .39 .48 1"/>
 <body name="lid" pos="0 0 .18">
 <joint name="advance" type="slide" axis="0 0 1" range="-.005 .005" margin="0" armature=".001" damping=".15" frictionloss="0"/>
 <joint name="thread" type="hinge" axis="0 0 1" range="-12 1" margin="0" armature=".0001" damping=".00007" frictionloss=".0006"/>
 <inertial pos="0 0 -.012" mass=".017" diaginertia=".000005 .000005 .000002"/>
 <geom type="cylinder" size=".0045 .03" pos="0 0 -.036" contype="0" conaffinity="0" rgba=".63 .67 .73 1"/>
 """
        + "".join(
            f'<geom type="cylinder" size=".005 .00035" pos="0 0 {-0.007 - i * PITCH}" contype="0" conaffinity="0" rgba=".28 .37 .47 1"/>'
            for i in range(20)
        )
        + s[end:]
    )
    s = s.replace(
        "</worldbody>",
        f'</worldbody><equality><joint joint1="advance" joint2="thread" polycoef="0 {PITCH / (2 * np.pi)} 0 0 0" solref=".004 1" solimp=".9999 .9999 .001"/></equality>',
    )
    return s.replace(".98 .41 .07", ".1 .55 .84").replace(".98 .47 .08", ".1 .55 .84")


class Screw(gym.Env):
    def __init__(self, noise=None, trace=False, readings=1):
        self.readings = readings
        self.p = Plant("scene_screw.xml")
        self.noise = noise
        self.trace = trace
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (9,), dtype=np.float32)
        self.frames = self.episodes = self.wins = 0
        self.render_cb = None

    def obs(self):
        return np.clip(
            np.array(
                [
                    self.i / 1500,
                    *self.filt,
                    self.spin / 6.28,
                    *self.adjust * 100,
                    self.slip,
                ],
                np.float32,
            ),
            -10,
            10,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.p.m, self.p.d
        mj.mj_resetData(m, d)
        d.qpos[0] = 0.018
        d.qpos[6:16] = Q - CLOSE * 0.075
        d.ctrl[self.p.act[:10]] = d.qpos[6:16]
        d.ctrl[self.p.a[0]] = 0.018
        scale = self.noise if self.noise is not None else self.np_random.uniform(0, 3)
        self.error = (
            self.np_random.normal(size=(self.readings, 2)).mean(0) * 0.00012 * scale
        )
        self.seed_id = seed
        self.i = self.stable = self.total = self.spin = self.slip = self.peak = (
            self.depth_error
        ) = 0
        self.filt = np.zeros(3)
        self.low = np.full(3, np.inf)
        self.adjust = np.zeros(3)
        self.gaps = np.zeros(3, int)
        self.bad = False
        self.trace_rows = []
        mj.mj_forward(m, d)
        return self.obs(), {}

    def step(self, a):
        p = self.p
        m, d = p.m, p.d
        a = np.clip(a, -1, 1)
        reward = 0.0
        for _ in range(250):
            i = self.i
            t = i * 0.002
            target = 0.013 + 0.002 * a[:3] + self.adjust
            closing = np.array(
                [
                    ramp((t - 0.116) / 0.19),
                    ramp((t - 0.14) / 0.19),
                    ramp((t - 0.14) / 0.19),
                ]
            )
            q = Q + CLOSE * (-0.075 + np.repeat((target + 0.075) * closing, [4, 3, 3]))
            d.ctrl[p.act[:10]] = q + d.qfrc_bias[6:16] / 12
            d.ctrl[0] = d.qfrc_bias[5] / 60
            yaw = -6.36 * ramp((t - 0.45) / 2.1)
            yaw += np.clip(d.qpos[3] + self.spin, -0.06, 0.06) * ramp(
                (t - 2.2) / 0.26
            ) + a[3] * 0.015 * ramp((t - 2.1) / 0.35)
            h = 0.018 * (1 - ramp(t / 0.15)) + yaw * PITCH / (2 * np.pi)
            d.ctrl[p.a] = np.array(
                [h, *(self.error * ramp(t / 0.11)), yaw, 0]
            ) + d.qfrc_bias[:5] / np.array([18000, 26000, 26000, 450, 450])
            mj.mj_step(m, d)
            f, stand, other = observe(p)
            self.filt = 0.85 * self.filt + 0.15 * f
            self.peak = max(self.peak, -min(d.contact.dist, default=0) * 1000)
            self.bad |= bool(
                stand or other or self.peak > 2 or not np.isfinite(d.qpos).all()
            )
            if i == 225:
                self.zero = d.qpos[-1]
            if i >= 225:
                self.spin = float(self.zero - d.qpos[-1])
                self.slip = abs(self.spin + d.qpos[3])
                self.low = np.minimum(self.low, f)
                self.gaps += f < 0.01
                if i % 10 == 0:
                    self.adjust = np.clip(
                        0.93 * self.adjust
                        + 0.0006
                        * (
                            np.array([1.55, 0.86, 0.97])
                            + min(0.35, self.slip)
                            - self.filt
                        ),
                        -0.004,
                        0.004,
                    )
            depth = -d.qpos[-2] * 1000
            self.depth_error = max(
                self.depth_error, abs(depth + d.qpos[-1] * PITCH * 1000 / (2 * np.pi))
            )
            self.stable = (
                self.stable + 1
                if self.spin >= 2 * np.pi
                and abs(d.qvel[-1]) < 0.1
                and abs(d.qvel[-2]) < 0.001
                and abs(depth - 1.5) <= 0.08
                else 0
            )
            self.i += 1
            if self.i % 10 == 0:
                self.frames += 1
                reward += (
                    0.03 * int(min(f) > 0.01)
                    - 0.03 * self.slip
                    - 0.003 * max(0, max(f) - 2)
                )
                if self.trace:
                    self.trace_rows.append(
                        dict(
                            ms=self.i * 2,
                            forces=f.tolist(),
                            depth_mm=float(depth),
                            spin_deg=float(np.degrees(self.spin)),
                            speed=float(d.qvel[-1]),
                        )
                    )
                if self.render_cb:
                    self.render_cb(self)
        done = self.i == 1500
        if done:
            ok = bool(
                self.stable >= 50
                and not self.gaps.any()
                and not self.bad
                and self.depth_error < 0.08
            )
            reward += 12 * ok - 2 * int(self.gaps.any())
            self.episodes += 1
            self.wins += int(ok)
            self.result = dict(
                seed=self.seed_id,
                ok=ok,
                xy_mm=(self.error * 1000).tolist(),
                turn=float(np.degrees(self.spin)),
                depth_mm=float(depth),
                pitch_error_mm=float(self.depth_error),
                stable_ms=self.stable * 2,
                peak_mm=float(self.peak),
                low_N=self.low.tolist(),
                gaps=self.gaps.tolist(),
                bad=self.bad,
            )
            assert not d.qfrc_applied.any() and not d.xfrc_applied.any()
        self.total += float(reward)
        return self.obs(), float(reward), done, False, {}
