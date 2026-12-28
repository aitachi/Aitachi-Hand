"""Online mesh gap prediction, contact interlock and bounded relief."""

from pathlib import Path

import mujoco as mj
import numpy as np

from gx import PolicyTrial

OUT = Path(__file__).resolve().parent / "handoff"
HARD = ("hex", "fillet30", "fillet65")


class Guard(PolicyTrial):
    low = 0.0

    def __init__(self, depth=0.25, lead=0, force=0.04, gate=True):
        super().__init__("4")
        self.depth, self.lead, self.force, self.gate = depth, lead, force, gate

    def offset(self, a):
        raw = super().offset(a)
        if self.shape not in HARD:
            return raw
        if len(a) == 300:
            t = a % (np.pi / 3) - np.pi / 6
            scale = {"hex": 1, "fillet30": 0.7, "fillet65": 0.35}[self.shape]
            return scale * self.radius * (np.cos(np.pi / 6) / np.cos(t) - 1)
        return self.predict_gap(a)

    def reset(self, *args):
        o = super().reset(*args)
        self.blocked = self.vent = 0
        self.relief = np.zeros(3)
        self.phase = (np.arange(180)[:, None] / 180 + np.arange(3) / 3) % 1
        self.free = np.clip(
            np.minimum((self.phase - 0.71) / 0.055, (0.94 - self.phase) / 0.05), 0, 1
        )
        self.scratch = mj.MjData(self.e.m)
        return o

    def predict_gap(self, a):
        # Rigid-body query in scratch data. Never set simulator state.
        e = self.e
        m = e.m
        d = self.scratch
        yaw = self.theta[300:, 0] - a[:, 0] + self.lead
        dr = np.empty_like(a)
        idx = list(range(0, 180, 6)) + [179]
        d.qpos[18] = 0.186
        for i in idx:
            d.qpos[19:23] = [np.cos(yaw[i] / 2), 0, 0, np.sin(yaw[i] / 2)]
            d.qpos[:10] = self.nom[i]
            mj.mj_fwdPosition(m, d)
            dr[i] = [mj.mj_geomDistance(m, d, g, e.ids[3], 0.01, None) for g in e.t]
        for j in range(3):
            dr[:, j] = np.interp(np.arange(180), idx, dr[idx, j])
        return -dr + (0.001 * self.free - 0.001 * self.depth * (1 - self.free))

    def adjust(self, e, i, q):
        if e.i < 300 or i >= 180 or e.turn >= 20:
            return q
        f = e.x[e.i - 1, 29:32]
        self.relief = 0.78 * self.relief + self.force * np.clip(f - 2, 0, 4) * 0.001
        self.vent += int(max(f) > 2)
        v = (
            self.relief.copy()
            - self.low * np.clip(1 - f, 0, 1) * (1 - self.free[i]) * 0.001
        )
        if self.gate:
            k = (2 - i // 60) % 3
            if i % 60 < 22 and min(f[(k + 1) % 3], f[(k + 2) % 3]) < 0.05:
                v[k] -= 0.00125 * self.free[i, k]
                self.blocked += 1
        return q + self.G[300 + i] @ v

    def step(self, a, mode="policy"):
        if self.shape not in HARD:
            return super().step(a, mode)
        self.e.adjust = self.adjust
        try:
            return super().step(a, mode)
        finally:
            self.e.adjust = None

    def run(self, c, pi=None):
        r = super().run(c, pi)
        r.update(blocked=self.blocked, vent=self.vent)
        return r


if __name__ == "__main__":
    for seed in range(61000000, 61000006):
        g = Guard()
        v = g.run((28, 0, seed, 20, "cal", "predict", "hex"))
        print(
            seed,
            *[
                round(v[k], 3)
                for k in (
                    "spin",
                    "steps",
                    "low_mm",
                    "lift_height_mm",
                    "peak",
                    "min_pairs",
                    "blocked",
                    "vent",
                )
            ],
        )
