"""Cross-entropy method for the cyclic grasp. Prints JSONL (generation, fitness, best, mean).
The 105-frame search surrogate uses world yaw. Full trials separately enforce
palm-relative progress, support, contact, collisions and braking.
"""

from envs.coin_v2 import AitachiCoinV2, stroke
import numpy as np
import mujoco

engine = None


def run(par, steps=150, seed=0):
    global engine
    if engine is None:
        engine = AitachiCoinV2()
    c = engine.core
    d, m = c.data, c.model
    q = np.zeros(c.n_joints)
    c.reset_state(q)
    p = c.palm_position()
    x, y, am, ar, _, _, bm, br, _, _, _, span = par
    rng = np.random.default_rng(seed)
    q[7:13] = [am - bm / 2, 1.66 - span / 2, 1.69, ar - br / 2, 1.66 + span / 2, 1.60]
    c.reset_state(q)
    c.place_object(
        p + np.array([x, y, 22]) * 0.001,
        np.array([1.0, 0, 0, 0]),
        0.0012,
        0.5,
        0.06,
        rng=rng,
    )
    mujoco.mj_step(m, d, nstep=100)
    angle = 0
    mx = 0
    pos = c.object_position()
    maxdist = 0
    yaw = np.arctan2(d.xmat[c.object_body][3], d.xmat[c.object_body][0])
    pen = 0
    for i in range(steps):
        command = np.clip(stroke(i, par), c.joint_lower[7:13], c.joint_upper[7:13])
        ids = c.actuator_ids[7:13]
        d.ctrl[ids] += np.clip(command - d.ctrl[ids], -0.15, 0.15)
        mujoco.mj_step(m, d, nstep=10)
        rotation = d.xmat[c.object_body]
        a1 = np.arctan2(rotation[3], rotation[0])
        angle += np.degrees((a1 - yaw + np.pi) % (2 * np.pi) - np.pi)
        yaw = a1
        mx = max(mx, abs(d.qvel[-1]))
        maxdist = max(maxdist, np.linalg.norm(c.object_position() - pos) * 1000)
        pen = max(pen, -d.contact.dist.min(initial=0) * 1000)
        if maxdist > 22 or rotation[8] < 0.8:
            break
    return np.round([angle, i, maxdist, mx, pen], 2)


base = [-4, -7, 0, 0, 3.44, 3.44, 0.3, 0.22, 0.13, 12, 0.6, 0.16]


def fitness(arg):
    par, gen = arg
    rows = np.array([run(par, 105, 100 + gen * 3 + j) for j in range(2)])
    scores = (
        -rows[:, 0]
        - 2 * rows[:, 2]
        - 20 * rows[:, 4]
        - np.maximum(0, 104 - rows[:, 1]) * 2
    )
    return float(scores.mean() * 0.6 + scores.min() * 0.4)


if __name__ == "__main__":
    import json, multiprocessing as mp

    init = np.array(
        [0.8, 1.3, 0.05, 0.05, 0.022, 0.023, 0.09, 0.11, 0.032, 1.6, 0.06, 0.035]
    )
    lo = np.array([-8, -12, -0.18, -0.18, 3.39, 3.38, 0.04, -0.15, 0.07, 7, 0.42, 0.07])
    hi = np.array([1, -1, 0.18, 0.18, 3.55, 3.56, 0.5, 0.5, 0.24, 18, 0.76, 0.24])
    avg = np.array(base)
    std = init.copy()
    rng = np.random.default_rng(414)
    with mp.Pool(6) as pool:
        for gen in range(15):
            pars = np.clip(avg + rng.normal(size=(54, len(avg))) * std, lo, hi)
            pars[0] = avg
            pars[:, 9] = np.rint(pars[:, 9])
            score = np.array(pool.map(fitness, [(p, gen) for p in pars]))
            elite = pars[np.argsort(-score)[:9]]
            avg = 0.2 * avg + 0.8 * elite.mean(0)
            std = np.maximum(init * 0.09, 0.25 * std + 0.75 * elite.std(0))
            print(
                json.dumps([gen, score.max(), elite[0].tolist(), avg.tolist()]),
                flush=True,
            )
