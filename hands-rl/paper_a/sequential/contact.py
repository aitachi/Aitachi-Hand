"""Post-lock transfer. MuJoCo rail with collision stops and matched free rail."""

import math

import mujoco as mj
import numpy as np

from study import P
from validate import merge


def scene(stops):
    wall = '<geom type="box" size=".05 .12 .12" pos="{} 0 0"/>'
    walls = wall.format(0.48) + wall.format(-0.48) if stops else ""
    xml = f"""<mujoco><option timestep=".01" gravity="0 0 0" integrator="implicitfast"/>
    <worldbody>{walls}<body><joint name="drive" type="slide" axis="1 0 0" damping=".28" stiffness=".85"/>
    <geom type="box" size=".05 .05 .05" mass=".95"/></body></worldbody>
    <actuator><motor joint="drive" gear="3" ctrllimited="true" ctrlrange="-1 1"/></actuator></mujoco>"""
    return mj.MjModel.from_xml_string(xml)


def experiment(stops, w):
    rng = np.random.default_rng(83941)
    n = 64
    model = scene(stops)
    d = mj.MjData(model)
    x = np.empty((24, n, 8))
    y = np.empty((24, 5, n, 4))
    s = np.empty_like(y)
    touched = np.zeros((24, n), bool)

    def advance(ctrl):
        d.ctrl[0] = ctrl
        mj.mj_step(model, d, nstep=8)
        return float(d.qpos[0]), float(d.qvel[0])

    for i, weights in enumerate(w):
        a0, a1, a2, a3 = map(float, weights)

        def policy(p, v, a0=a0, a1=a1, a2=a2, a3=a3):
            return math.tanh(p * a0 + v * a1 + p * abs(p) * a2 + v * abs(v) * a3)

        for k in range(n):
            mj.mj_resetData(model, d)
            p = rng.uniform(-0.34, 0.34)
            v = rng.uniform(-2.2, 2.2)
            d.qpos[0], d.qvel[0] = p, v
            a = rng.uniform(-0.32, 0.32)
            m = rng.normal(a, 0.05)
            hist = []
            for _ in range(16):
                u = policy(p, v)
                hist.append([u, p, v])
                p, v = advance(u - m + a)
                touched[i, k] |= d.ncon > 0
            h = np.array(hist)
            dv = np.diff(np.r_[h[:, 2], v]) / 0.08
            h -= h.mean(0)
            beta = np.linalg.solve(h.T @ h + 0.003 * np.eye(3), h.T @ dv)
            start = (p, v, d.qacc_warmstart.copy(), d.time)
            b = np.clip(
                (a if rng.random() > 0.45 else -a) + rng.normal(0, 0.07), -0.4, 0.4
            )
            z = rng.normal(b, 0.18)
            sensor = np.clip(rng.normal(b, 0.045), -0.4, 0.4)
            pilot = np.clip(0.55 * z, -0.4, 0.4)
            x[i, k] = [m, z, p, v, policy(p, v), *beta]
            for age in range(5):
                for arm in range(4):
                    if age and arm in (0, 3):
                        y[i, age, k, arm] = y[i, 0, k, arm]
                        s[i, age, k, arm] = s[i, 0, k, arm]
                        continue
                    p, v, warm, tm = start
                    mj.mj_resetData(model, d)
                    d.qpos[0], d.qvel[0], d.time = p, v, tm
                    d.qacc_warmstart[:] = warm
                    for j in range(16):
                        corr = (
                            (pilot, pilot, min(0.4, max(-0.4, m)), 0)[arm]
                            if j < 4 * age
                            else (pilot, sensor, sensor, 0)[arm]
                        )
                        p, v = advance(policy(p, v) + b - corr)
                    e = p * p + 0.18 * v * v
                    y[i, age, k, arm] = math.exp(-e / 0.06)
                    s[i, age, k, arm] = e < 0.04
    assert np.array_equal(y[:, 4, :, 0], y[:, 4, :, 1])
    assert np.array_equal(y[:, 0, :, 1], y[:, 0, :, 2])
    np.savez_compressed(
        P / f"rail{stops}.npz",
        x=x,
        w=w,
        y=y,
        success=s,
        touched=touched,
        version=mj.__version__,
    )
    print(stops, touched.sum(), flush=True)


if __name__ == "__main__":
    data = merge()
    for stops in [0, 1]:
        experiment(stops, data["w"][data["task"] == 5])
