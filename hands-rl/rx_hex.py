"""Contact-distance correction using the native fingertip meshes."""

from functools import lru_cache
from multiprocessing import Pool

import mujoco as mj
import numpy as np

from cg import write
from nx_control import shaped
from rx_control import OUT, Servo, bare, engine, mapping, plan, ref


@lru_cache(None)
def table(d, k):
    _angles, G = mapping(d, k)
    cyl = engine(d)
    e = shaped(d, "hex")
    q = ref(d, k, "cal")
    path = np.vstack([q["pre"], q["loop"]])
    offset = (
        np.array(bare.OFFSET) + np.array(plan(d, k, "cal")[:3]) * 0.001 + [0, 0, 0.18]
    )
    cyl.m.body("stage").pos[:] = offset
    e.m.body("stage").pos[:] = offset
    a, b = mj.MjData(cyl.m), mj.MjData(e.m)
    grid = np.empty((480, 30, 3))
    for i, x in enumerate(path):
        a.qpos[:10] = x
        a.qpos[18] = 0.18 + 0.006 * np.clip((i - 90) / 160, 0, 1)
        mj.mj_forward(cyl.m, a)
        target = bare.measure(cyl.m, cyl.t, a)[0]
        b.qpos[18] = a.qpos[18]
        for j in range(30):
            theta = j * np.pi / 90
            b.qpos[19:23] = [np.cos(theta / 2), 0, 0, np.sin(theta / 2)]
            dq = np.zeros(3)
            for _ in range(2):
                b.qpos[:10] = x + G[i] @ dq
                mj.mj_forward(e.m, b)
                dq += target - bare.measure(e.m, e.t, b)[0]
            grid[i, j] = dq
    return grid


class Distance(Servo):
    def reset(self, d, j, *args, **kw):
        self.grid = table(d, j)
        return super().reset(d, j, *args, **kw)

    def offset(self, angles):
        n = len(angles)
        rows = np.arange(300) if n == 300 else np.arange(300, 480)
        yaw = (self.theta[rows] - angles)[:, 0]
        index = np.rad2deg(yaw) / 2
        a = np.floor(index).astype(int)
        w = (index - a)[:, None]
        return self.scale * (
            (1 - w) * self.grid[rows, a % 30] + w * self.grid[rows, (a + 1) % 30]
        )


def job(t):
    d, seed, s = t
    return Distance(scale=s).run((d, 0, seed, 20, "cal", "predict", "hex"))


if __name__ == "__main__":
    for d in (26, 28, 30):
        table(d, 0)
    with Pool(12) as pool:
        out = {}
        for scale in [0.7, 0.85, 1.0, 1.1]:
            a = pool.map(
                job,
                [
                    (d, 22700000 + 100 * d + i, scale)
                    for d in (26, 28, 30)
                    for i in range(20)
                ],
            )
            out[str(scale)] = a
            print(scale, sum(r["ok"] for r in a), max(r["spin"] for r in a), flush=True)
        write(OUT / "hex.json", out)
