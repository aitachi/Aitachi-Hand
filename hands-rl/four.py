import json
import multiprocessing as mp
from pathlib import Path
from envs.coin_v2 import AitachiCoinV2, BEST
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent / "grip"
TIPS = (
    "right_I-FingerTipAssembly_ec49c16c",
    "right_M-FingerTipAssembly_34afb748",
    "right_M-FingerTipAssembly_424a8e75",
    "right_P-FingerTipAssembly_cd219176",
)


def make():
    e = AitachiCoinV2(palm_mu=1.2, params=(1, -8.5, *BEST[2:]))
    c = e.core
    m = c.model
    e.ids = [
        next(
            i
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == m.body(b).id and m.geom_contype[i]
        )
        for b in TIPS
    ]
    e.tips = set(e.ids)
    m.geom_friction[e.ids] = [1.25, 0.001, 0.0001]
    c.hold_pose[4:] = [
        0.37,
        1.62,
        1.56,
        0.02,
        1.65,
        1.65,
        -0.03,
        1.65,
        1.65,
        -0.39,
        1.6,
        1.52,
    ]
    return e


def movement(x):
    inner = x[2:50].reshape(8, 6)
    side = x[50:].reshape(4, 6).repeat(2, axis=0)
    return np.column_stack([side[:, :3], inner, side[:, 3:]])


def run(e, x, seed, limit=150, trace=None):
    e.params = (*x[:2], *BEST[2:])
    e.max_steps = limit
    e.reset(seed=seed)
    c = e.core
    d = c.data
    m = c.model
    cyc = movement(x)
    hit = np.zeros(4, int)
    drive = np.zeros(4)
    push = np.zeros(4, int)
    tau = np.zeros(4)
    f = np.zeros(6)
    peak = c.max_penetration_mm()
    back = 0
    air = 0
    cycles = [set() for _ in range(4)]
    for t in range(limit):
        j = t if e.brake_at is None else e.brake_at
        q = cyc[j % len(cyc)].copy()
        if e.brake_at is not None:
            q[[2, 5, 8, 11]] -= 0.19
        a = np.zeros(16, np.float32)
        a[4:] = np.clip(
            2 * (q - c.hold_pose[4:]) / c.joint_span[4:] / e.residual_scale, -1, 1
        )
        old = e.spin_acc
        _, _, done, tr, info = e.step(a)
        da = old - e.spin_acc
        back += max(-da, 0)
        air += int(not info["supported"])
        peak = max(peak, info["max_penetration_mm"])
        tau[:] = 0
        active = np.zeros(4, bool)
        for ix, co in enumerate(d.contact):
            g, h = co.geom
            if e.coin not in (g, h):
                continue
            other = h if g == e.coin else g
            if other not in e.tips:
                continue
            mujoco.mj_contactForce(m, d, ix, f)
            if f[0] < 0.001:
                continue
            r = e.ids.index(other)
            active[r] = True
            force = co.frame.reshape(3, 3).T @ f[:3] * (1 if h == e.coin else -1)
            offset = co.pos - c.object_position()
            tau[r] += offset[1] * force[0] - offset[0] * force[1]
        hit += active
        positive = (tau > 1e-6) & (da > 1e-4)
        push += positive
        for finger in np.flatnonzero(positive):
            cycles[finger].add(t // 8)
        drive += np.maximum(tau, 0) * max(da, 0)
        if trace:
            trace(e, active, tau, da, push.copy())
        if done or tr:
            break
    ok = bool(
        info["is_success"]
        and peak <= 2
        and min(push) >= 5
        and min(drive) > 1e-6
        and min(map(len, cycles)) >= 3
    )
    score = (
        -e.spin_acc
        - 0.35 * back
        - 0.025 * air
        - 2 * int(done and not info["is_success"])
        - 0.12 * peak
        + np.minimum(push, 4).sum() * 0.075
        + min(push.min(), 4) * 0.12
        + np.minimum(drive * 1e6, 10).sum() * 0.012
        + (3 + (limit - e.step_count) * 0.03) * ok
    )
    return dict(
        seed=seed,
        success=ok,
        deg=round(float(-np.degrees(e.spin_acc)), 3),
        steps=e.step_count,
        cycles=list(map(len, cycles)),
        hit=hit.tolist(),
        push=push.tolist(),
        work_proxy_uJ=(drive * 1e6).round(3).tolist(),
        peak=float(peak),
        air=air,
        still=e.still,
        score=float(score),
    )


env = None


def trial(args):
    global env
    if env is None:
        env = make()
    return run(env, *args)


def search():
    rng = np.random.default_rng(190)
    mean = np.array(json.loads((ROOT / "four_start.json").read_text()))
    width = np.r_[0.55, 0.46, np.tile([0.042, 0.024, 0.024], 24)]
    with mp.Pool(12) as pool:
        for gen in range(24):
            pop = mean + rng.normal(size=(36, len(mean))) * width
            pop[0] = mean
            results = pool.map(
                trial, [(p, 5300 + gen % 9, 150) for p in pop], chunksize=1
            )
            top = np.argsort([-r["score"] for r in results])[:7]
            mean = 0.25 * mean + 0.75 * pop[top].mean(0)
            width = np.maximum(width * 0.92, 0.35 * width + 0.65 * pop[top].std(0))
            print(
                json.dumps(
                    dict(
                        gen=gen,
                        best=results[top[0]],
                        x=pop[top[0]].tolist(),
                        mean=mean.tolist(),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    search()
