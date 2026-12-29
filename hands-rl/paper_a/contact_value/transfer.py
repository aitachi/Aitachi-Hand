"""Independent MuJoCo stop intervention on frozen hard-stop controllers."""

import math

import mujoco as mj
import numpy as np

from gate import P, read


def world(stop):
    wall = '<geom type="box" size=".05 .12 .12" pos="{} 0 0"/>'
    walls = wall.format(0.48) + wall.format(-0.48) if stop else ""
    return mj.MjModel.from_xml_string(f"""<mujoco><option timestep=".01" gravity="0 0 0" integrator="implicitfast"/>
    <worldbody>{walls}<body><joint name="drive" type="slide" axis="1 0 0" damping=".28" stiffness=".85"/>
    <geom type="box" size=".05 .05 .05" mass=".95"/></body></worldbody>
    <actuator><motor joint="drive" gear="3" ctrllimited="true" ctrlrange="-1 1"/></actuator></mujoco>""")


def simulate(stop, w):
    model = world(stop)
    d = mj.MjData(model)
    n = 48
    L = len(w)
    state = np.empty((L, n, 4))
    history = np.empty((L, n, 16, 5))
    y = np.empty((L, 5, n, 3))
    ok = np.empty_like(y, bool)
    hit = np.zeros((L, n), bool)
    when = np.zeros_like(hit, int)

    def advance(a, i, event):
        model.dof_damping[0] = 1.4 if i >= event else 0.28
        d.ctrl[0] = a
        mj.mj_step(model, d, nstep=8)
        return float(d.qpos[0]), float(d.qvel[0])

    for row, weights in enumerate(w):
        # Exact common draws across algorithms and contact conditions.
        rng = np.random.default_rng(1487300 + row // 5)
        a0, a1, a2, a3 = map(float, weights)

        def motor(x, v, a0=a0, a1=a1, a2=a2, a3=a3):
            return math.tanh(a0 * x + a1 * v + a2 * x * abs(x) + a3 * v * abs(v))

        for k in range(n):
            mj.mj_resetData(model, d)
            event = [99, 11, 18][k % 3]
            when[row, k] = event
            x = rng.uniform(-0.34, 0.34)
            v = rng.uniform(-2.2, 2.2)
            d.qpos[0] = x
            d.qvel[0] = v
            a = rng.uniform(-0.32, 0.32)
            m = rng.normal(a, 0.05)
            for j in range(16):
                u = motor(x, v)
                x1, v1 = advance(u - m + a, j, event)
                history[row, k, j] = [
                    x,
                    v,
                    u,
                    (v1 - v) / 0.08,
                    -d.qfrc_constraint[0] + rng.normal(0, 0.08),
                ]
                hit[row, k] |= d.ncon > 0
                x, v = x1, v1
            b = np.clip(rng.normal(-a if rng.random() < 0.45 else a, 0.07), -0.4, 0.4)
            z = rng.normal(b, 0.18)
            sensor = np.clip(rng.normal(b, 0.045), -0.4, 0.4)
            fallback = np.clip(0.55 * z, -0.4, 0.4)
            state[row, k] = [m, z, x, v]
            start = x, v, d.qacc_warmstart.copy(), d.time
            for age in range(5):
                for arm in range(3):
                    if arm == 0 and age:
                        y[row, age, k, arm] = y[row, 0, k, arm]
                        ok[row, age, k, arm] = ok[row, 0, k, arm]
                        continue
                    x, v, warm, tm = start
                    mj.mj_resetData(model, d)
                    d.qpos[0], d.qvel[0], d.time = x, v, tm
                    d.qacc_warmstart[:] = warm
                    for j in range(16):
                        correction = (
                            (fallback, fallback, min(0.4, max(-0.4, m)))[arm]
                            if j < age * 4
                            else (fallback, sensor, sensor)[arm]
                        )
                        x, v = advance(motor(x, v) + b - correction, j + 16, event)
                    e = x * x + 0.18 * v * v
                    y[row, age, k, arm] = math.exp(-e / 0.06)
                    ok[row, age, k, arm] = e < 0.04
    assert np.array_equal(y[:, 4, :, 0], y[:, 4, :, 1]) and np.array_equal(
        y[:, 0, :, 1], y[:, 0, :, 2]
    )
    assert stop or not hit.any()
    np.savez_compressed(
        P / f"rail{stop}.npz",
        history=history,
        state=state,
        w=w,
        y=y,
        ok=ok,
        hit=hit,
        when=when,
        task=np.full(L, 10 + stop),
        method=np.tile(np.arange(5), 24),
        seed=np.repeat(np.arange(6401, 6425), 5),
        version=mj.__version__,
    )
    print(stop, hit.sum(), flush=True)


if __name__ == "__main__":
    weights = []
    for i in range(1, 25):
        d = read("hold" + str(i))
        weights.extend(d["w"][d["task"] == 6])
    for stop in (0, 1):
        simulate(stop, np.array(weights))
