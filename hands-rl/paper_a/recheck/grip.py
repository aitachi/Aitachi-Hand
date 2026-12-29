"""ORCA frozen-motor contact compensation. Only the fingers receive commands."""

import json
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bound"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bare
from hand import MATERIALS, OUT, actor, cg_core, make


@lru_cache(None)
def matrix():
    e = cg_core.Engine(28, 23)
    m = e.m
    d = mj.MjData(m)
    angles = []
    gains = []
    for i, u in enumerate(np.vstack((e.pre, e.loop))):
        d.qpos[:10] = u
        d.qpos[18] = 0.18 + 0.006 * np.clip((i - 90) / 160, 0, 1)
        mj.mj_forward(m, d)
        points = bare.contact(m, e.t, d)[1]
        J = np.empty((9, m.nv))
        for k, g in enumerate(e.t):
            mj.mj_jac(m, d, J[3 * k : 3 * k + 3], None, points[k], m.geom_bodyid[g])
        a = np.arctan2(points[:, 1], points[:, 0])
        B = np.zeros((9, 3))
        for k in range(3):
            B[3 * k : 3 * k + 2, k] = [np.cos(a[k]), np.sin(a[k])]
        j = J[:, :10]
        angles.append(a)
        gains.append(j.T @ np.linalg.solve(j @ j.T + np.eye(9) * 1e-7, B))
    return np.array(angles), np.array(gains)


def run(case):
    seed, shape, i, j, mode = case[:5]
    variant = case[5] if len(case) > 5 else "prior"
    code = 150000000 + seed * 10000 + 100 * i + j
    pi = actor(OUT / f"joint_{seed}.npz")
    bank = make(28, shape)
    if 28 not in bank.pool:
        bank.pool[28] = cg_core.Engine(28, 23)
    e = bank.pool[28]
    theta, g = matrix()
    yaw = np.random.default_rng(code).uniform(-np.pi, np.pi)

    def corr(a):
        if shape == "hex":
            return 0.014 * (np.cos((a + np.pi / 6) % (np.pi / 3) - np.pi / 6) - 1)
        if shape == "round":
            return np.zeros_like(a)
        return 0.014 * (
            np.hypot(np.cos(a), (0.96 if shape == "oval" else 0.99) * np.sin(a)) - 1
        )

    delta = np.zeros((480, 10))
    bias = np.zeros(3)

    def adjust(e, h, q):
        if e.i >= 3900:
            if len(mode) < 6:
                return q
            r = min(h / e.brake_steps, 1.0)
            if getattr(e, "smooth", False):
                r = r * r * (3 - 2 * r)
            k = getattr(e, "hold_index", 6)

            def end(a):
                return delta[300 + a % 180] + mode[3] * e.rise[a] + mode[4] * e.arc[a]

            return (
                q
                + (1 - r) * end(-1)
                + r * end(k)
                - mode[5] * 0.001 * (g[300 + k] @ np.ones(3)) * r
            )
        ix = e.i if e.i < 300 else 300 + h
        if h == 0:
            end = 300 if ix == 0 else 480
            ang = (
                yaw
                if ix == 0
                else yaw
                + np.radians(e.x[e.i - 1, 41] + np.arange(180)[:, None] * 18.25 / 180)
            )
            radial = corr(theta[ix:end] - ang) * mode[0] - mode[1] * 0.001
            if ix:
                phase = (np.arange(180)[:, None] / 180 + np.arange(3) / 3) % 1
                radial += (
                    mode[2] * 0.001 * np.clip((0.11 - abs(phase - 0.835)) / 0.04, 0, 1)
                )
            delta[ix:end] = np.einsum("ijk,ik->ij", g[ix:end], radial)
        offset = delta[ix]
        if len(mode) > 3 and ix >= 300:
            offset = offset + mode[3] * e.rise[h] + mode[4] * e.arc[h]
        if len(mode) > 6 and e.i > 55:
            if h % 6 == 0:
                ang = yaw + np.radians(e.x[e.i - 1, 41])
                area = slice(ix, min(ix + 6, 480))
                radial = corr(theta[area] - ang) * mode[0] - mode[1] * 0.001
                if ix >= 300:
                    phase = (
                        np.arange(h, h + len(radial))[:, None] / 180 + np.arange(3) / 3
                    ) % 1
                    radial += (
                        mode[2]
                        * 0.001
                        * np.clip((0.11 - abs(phase - 0.835)) / 0.04, 0, 1)
                    )
                    support = np.clip((abs(phase[0] - 0.835) - 0.095) / 0.06, 0, 1)
                else:
                    support = 1.0
                forces = e.x[e.i - 6 : e.i, 29:32].mean(0)
                bias[:] = (
                    np.clip(
                        0.85 * bias + mode[6] * 0.001 * (forces - 0.9),
                        -0.00045,
                        0.00045,
                    )
                    * support
                )
                delta[area] = np.einsum("ijk,ik->ij", g[area], radial + bias)
            offset = (
                delta[ix]
                if ix < 300
                else delta[ix] + mode[3] * e.rise[h] + mode[4] * e.arc[h]
            )
        return q + offset

    e.adjust = adjust if any(mode) else None
    cnt = []
    read2 = []

    def controller(o):
        t = len(cnt)
        cnt.append(t)
        x = o.copy()
        x[11:13] = [1, 1] if t < 10 else [1, 0]
        if variant != "prior":
            if t == 5 and i % 2:
                e.configure(23, *MATERIALS[(j + 2) % 6])
            if t == 6 and variant == "active":
                read2.append(bool(abs(x[2]) > 0.35 or min(x[7:10]) < 0.3))
            k = (j + 2) % 6 if i % 2 and any(read2) else j
            mu, rho = MATERIALS[k]
            if t < 10:
                x[11:13] = [(mu - 1.1) * 10, (rho - 0.002) * 1000]
        u = pi(x).astype(float)
        u[2] = 0.3 * u[2] - 0.8 * x[2] + 0.43 * x[12]
        return u

    r = bank.run((28, j, code), 23, controller)
    return dict(
        variant=variant,
        second=any(read2),
        seed=seed,
        shape=shape,
        i=i,
        j=j,
        mode=mode,
        calls=len(cnt),
        lift=(e.x[299, 18] - 0.18) * 1000,
        **{
            k: r[k]
            for k in (
                "ok",
                "spin",
                "speed",
                "peak",
                "steps",
                "min_pairs",
                "clear",
                "alternate",
                "swaps",
                "other",
                "slip",
            )
        },
    )


def test(name, cases):
    with Pool(3) as pool, open(f"runs/{name}.jsonl", "x") as f:
        for row in pool.imap(run, cases):
            f.write(json.dumps(row, default=float) + "\n")
            f.flush()


if __name__ == "__main__":
    test(
        "pilot",
        [
            (11, s, i, 2, m)
            for s in ["oval", "hex"]
            for m in [[0, 0, 0], [1, 0, 0], [1, 0.08, 0.3], [0.8, 0.08, 0.15]]
            for i in range(4)
        ],
    )
