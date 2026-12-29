"""Zero-shot transfer to a coupled MuJoCo two-link arm with shoulder sensing."""

import math

import mujoco as mj
import numpy as np

from decision import R, read

XML = """<mujoco>
<option timestep=".01" gravity="0 0 0"/>
<worldbody><body><joint axis="0 0 1" range="-40 40" armature=".38" stiffness=".65" damping=".35"/>
<geom type="capsule" size=".035" fromto="0 0 0 .65 0 0" mass="1" contype="0" conaffinity="0"/>
<body pos=".65 0 0"><joint axis="0 0 1" range="-55 55" armature=".32" stiffness=".3" damping=".45"/>
<geom type="capsule" size=".035" fromto="0 0 0 .55 0 0" mass=".65" contype="0" conaffinity="0"/>
</body></body></worldbody></mujoco>"""


def simulate(n=48):
    assert (R.parent / "lock.json").exists()
    model = mj.MjModel.from_xml_string(XML)
    d = mj.MjData(model)
    data = [read(R / f"hold{i}.npz") for i in range(1, 25)]
    weights = np.concatenate([a["w"][a["task"] == 6] for a in data])
    size = len(weights), n
    state = np.empty((*size, 4))
    history = np.empty((*size, 16, 5))
    y = np.empty((len(weights), 4, n, 2))
    ok = np.zeros_like(y, bool)
    when = np.empty(size, int)
    hit = np.zeros(size, bool)
    for row, vec in enumerate(weights.tolist()):
        rng = np.random.default_rng(998100 + row // 5)

        def step(j, residual, coef=vec):
            model.dof_damping[0] = 1.5 if j >= switch else 0.35  # noqa: B023
            x, q = d.qpos
            v, dq = d.qvel
            motor = math.tanh(
                coef[0] * x + coef[1] * v + coef[2] * x * abs(x) + coef[3] * v * abs(v)
            )
            d.qfrc_applied[:] = [
                3 * max(-1, min(1, motor + residual)),
                2 * math.tanh(-1.5 * q - 0.85 * dq),
            ]
            mj.mj_step(model, d, nstep=8)
            return x, v, motor, (d.qvel[0] - v) / 0.08, d.qfrc_constraint[0]

        for i in range(n):
            mj.mj_resetData(model, d)
            d.qpos[:] = rng.uniform(-0.65, 0.65, 2)
            d.qvel[:] = rng.uniform(-1, 1, 2)
            switch = when[row, i] = rng.choice([11, 18, 99])
            a = rng.uniform(-0.32, 0.32)
            m = a + rng.normal(0, 0.05)
            for j in range(16):
                history[row, i, j] = step(j, a - m)
                hit[row, i] |= abs(history[row, i, j, 4]) > 1e-8
                history[row, i, j, 4] += rng.normal(0, 0.08)
            b = np.clip(
                (1 - 2 * (rng.random() < 0.45)) * a + rng.normal(0, 0.07), -0.4, 0.4
            )
            z = b + rng.normal(0, 0.18)
            sensor = np.clip(b + rng.normal(0, 0.045), -0.4, 0.4)
            pilot = np.clip(0.55 * z, -0.4, 0.4)
            state[row, i] = [m, z, d.qpos[0], d.qvel[0]]
            base = np.r_[d.qpos, d.qvel, d.qacc_warmstart]
            for branch in [-1, 0, 1, 2, 3]:
                mj.mj_resetData(model, d)
                d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = (
                    base[:2],
                    base[2:4],
                    base[4:],
                )
                for j in range(16):
                    step(16 + j, b - (sensor if 0 <= branch * 4 <= j else pilot))
                energy = d.qpos @ d.qpos + 0.18 * (d.qvel @ d.qvel)
                index = (
                    row,
                    slice(None) if branch < 0 else branch,
                    i,
                    int(branch >= 0),
                )
                y[index] = math.exp(-energy / 0.06)
                ok[index] = energy < 0.04
    np.savez_compressed(
        R / "arm.npz",
        w=weights,
        state=state,
        history=history,
        y=y,
        ok=ok,
        hit=hit,
        when=when,
        method=np.tile(np.arange(5), 24),
        seed=np.repeat(np.arange(8401, 8425), 5),
    )


if __name__ == "__main__":
    simulate()
