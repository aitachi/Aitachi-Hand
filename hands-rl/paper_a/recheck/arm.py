"""MuJoCo zero-shot policy transfer. No claim of group coverage off the calibrated library."""

import math
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
R = Path("runs")
sys.path.insert(0, str(BASE / "bound"))
# Parse the previous arm specification without importing a same-named module.
import ast

XML = next(
    ast.literal_eval(node.value)
    for node in ast.parse((BASE / "bound/arm.py").read_text()).body
    if isinstance(node, ast.Assign) and node.targets[0].id == "XML"
)


def robot():
    import mujoco as mj

    model = mj.MjModel.from_xml_string(XML)
    d = mj.MjData(model)
    features = []
    details = []
    K = 0.0074 / 0.0398
    for rep in range(24):
        with np.load(R / f"test{rep + 1}.npz") as cohort:
            weights = cohort["w"][cohort["task"] == 6]
        for method, coef in enumerate(weights.tolist()):
            rng = np.random.default_rng(771500 + rep)

            def step(j, offset, w=coef):
                model.dof_damping[0] = 1.5 if j >= switch else 0.35  # noqa: B023
                x, q = d.qpos
                v, dq = d.qvel
                u = math.tanh(
                    w[0] * x + w[1] * v + w[2] * x * abs(x) + w[3] * v * abs(v)
                )
                d.qfrc_applied[:] = [
                    3 * max(-1, min(1, u + offset)),
                    2 * math.tanh(-1.5 * q - 0.85 * dq),
                ]
                mj.mj_step(model, d, nstep=8)
                return x, v, u, (d.qvel[0] - v) / 0.08, d.qfrc_constraint[0]

            def snap():
                return np.r_[d.qpos, d.qvel, d.qacc_warmstart]

            def restore(base):
                mj.mj_resetData(model, d)
                d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = (
                    base[:2],
                    base[2:4],
                    base[4:],
                )

            for _ in range(48):
                mj.mj_resetData(model, d)
                d.qpos[:] = rng.uniform(-0.65, 0.65, 2)
                d.qvel[:] = rng.uniform(-1, 1, 2)
                switch = rng.choice([11, 18, 99])
                a = rng.uniform(-0.32, 0.32)
                m = a + rng.normal(0, 0.05)
                peak = 0
                for j in range(16):
                    peak = max(peak, abs(step(j, a - m)[4] + rng.normal(0, 0.08)))
                b = np.clip(
                    (1 - 2 * (rng.random() < 0.45)) * a + rng.normal(0, 0.07), -0.4, 0.4
                )
                z = b + rng.normal(0, 0.18)
                pilot = np.clip(0.55 * z, -0.4, 0.4)
                first = np.clip(b + rng.normal(0, 0.045), -0.4, 0.4)
                after = np.clip(b + (switch == 18) * rng.normal(0, 0.14), -0.4, 0.4)
                second = np.clip(after + rng.normal(0, 0.045), -0.4, 0.4)
                x, v = d.qpos[0], d.qvel[0]
                s = math.tanh(m * z / 0.0398 + 0.5 * math.log(0.55 / 0.45))
                residual = K * z + (1 - K) * m * s - pilot
                sig = math.sqrt(
                    K * 0.18**2 + (1 - K) ** 2 * m * m * (1 - s * s) + residual**2
                )
                f = [
                    abs(m) * 4,
                    abs(z) * 3,
                    abs(residual) * 12,
                    sig * 8,
                    abs(x) * 5,
                    abs(v) * 2,
                    math.log1p(peak),
                    x * residual * 50,
                    v * residual * 20,
                    math.exp(-(x * x + 0.18 * v * v) / 0.06),
                    -coef[0] / 3,
                ]
                base = snap()
                ff = [f]
                energy = []
                for correction in (pilot, first):
                    restore(base)
                    err = []
                    for j in range(4):
                        x, v, u, dv, L = step(
                            16 + j, (b if j < 2 else after) - correction
                        )
                        err.append(
                            (dv + 0.4 * v + 0.7 * x + L + rng.normal(0, 0.08)) / 3 - u
                        )
                    e = (err[2] + err[3]) / 2
                    pre = (err[0] + err[1]) / 2
                    shift = e - pre
                    x, v = d.qpos[0], d.qvel[0]
                    dec = math.exp(-(x * x + 0.18 * v * v) / 0.06)
                    ff.append(
                        f
                        + [
                            abs(e) * 10,
                            abs(pre) * 10,
                            abs(shift) * 10,
                            abs(x) * 6,
                            abs(v) * 3,
                            e * x * 50,
                            e * v * 20,
                            dec,
                            abs(correction - z) * 5,
                            abs(e + shift) * 6,
                            abs(e) * dec * 10,
                        ]
                    )
                    mid = snap()
                    for end in (correction, second):
                        restore(mid)
                        for j in range(20, 32):
                            step(j, after - end)
                        energy.append(d.qpos @ d.qpos + 0.18 * (d.qvel @ d.qvel))
                features.append(ff)
                details.append([method, switch, peak > 0.4, 9001 + rep, *energy])
    method, event, hit, seed, *en = np.array(details).T
    en = np.array(en).T
    np.savez_compressed(
        R / "arm_obs.npz",
        f0=np.array([x[0] for x in features]),
        f1=np.array([x[1:] for x in features]).transpose(1, 0, 2),
        method=method.astype(int),
        event=event,
        hit=hit.astype(bool),
        seed=seed,
        y=np.exp(-en / 0.06),
        ok=(en < 0.04).astype(float),
        task=method * 0 + 10,
    )


def infer():
    import torch as t

    from agent import act, load
    from evaluation import locked

    z = dict(np.load(R / "arm_obs.npz"))
    obs = {k: t.tensor(z.pop(k)).float().clip(-5, 5) for k in ["f0", "f1"]}
    obs["method"] = t.tensor(z["method"]).long()
    models, c = load(locked())
    z["candidate"] = act(models, obs, c).numpy()
    np.savez_compressed(R / "arm.npz", **z)


if __name__ == "__main__":
    if "infer" in sys.argv:
        infer()
    else:
        robot()
