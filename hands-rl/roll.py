"""Fixed stock hand, 2 mm rolling parameter. No change to the contact solver."""

import mujoco as mj
import numpy as np

import bare

OUT = bare.HERE / "roll2"
SHIFT = np.array([0.003, -0.0017, 0.0005])


def plant(shift=SHIFT):
    m, t, a = bare.plant(np.asarray(bare.OFFSET) + shift)
    m.geom_friction[t + [m.geom("wall").id, m.geom("stand").id], 2] = 0.002
    return m, t, a


class Engine(bare.Engine):
    def __init__(self, shift=SHIFT, feed=0.00015, gain=6.5, brake=32):
        def planner(*args, **kw):
            return bare.trajectory(*args, rise=feed, **kw)

        super().__init__(factory=lambda: plant(shift), planner=planner)
        m, t = self.m, self.t
        self.pinch_gain = gain
        self.brake_steps = brake
        self.rise = bare.trajectory(m, t, rise=feed + 0.00004)[1] - self.loop
        self.arc = bare.trajectory(m, t, rise=feed, distance=0.322)[1] - self.loop
        tmp = bare.pos(m, t, self.loop[0])
        tmp.qpos[18] = 0.186
        mj.mj_forward(m, tmp)
        self.local = np.einsum(
            "ijk,ij->ik",
            tmp.geom_xmat[t].reshape(3, 3, 3),
            bare.contact(m, t, tmp)[1] - tmp.geom_xpos[t],
        )

    def step(self, action):
        obs, r, done = super().step(action)
        if done:
            v = self.result
            r -= min(3.0, v["speed"] / 0.1 + v["slip"] / 0.003)
        return obs, r, done
