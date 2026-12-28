"""Support-function tracking with contact-load redistribution."""

from functools import lru_cache

import mujoco as mj
import numpy as np

import bare
from cg import read
from nx_control import Trial, classify, engine, plan, ref, signature
from rx_low import OUT

SHAPES = ("round", "polygon", "mild", "oval", "hex")


@lru_cache(None)
def coefficients(s):
    fits = [read(OUT / f"scan{i}.json")["models"][s] for i in (0, 2, 3)]
    return fits[0][0], np.mean([f[1] for f in fits], 0)


@lru_cache(None)
def mapping(d, k):
    e = engine(d)
    m, t = e.m, e.t
    m.body("stage").pos[:] = (
        np.array(bare.OFFSET) + np.array(plan(d, k, "cal")[:3]) * 0.001 + [0, 0, 0.18]
    )
    q = ref(d, k, "cal")
    path = np.vstack([q["pre"], q["loop"]])
    scratch = mj.MjData(m)
    jac = np.empty((9, m.nv))
    angle = []
    gains = []
    for i, x in enumerate(path):
        scratch.qpos[:10] = x
        scratch.qpos[18] = 0.18 + 0.006 * np.clip((i - 90) / 160, 0, 1)
        mj.mj_forward(m, scratch)
        p = bare.contact(m, t, scratch)[1]
        for j, g in enumerate(t):
            mj.mj_jac(m, scratch, jac[3 * j : 3 * j + 3], None, p[j], m.geom_bodyid[g])
        a = np.arctan2(p[:, 1], p[:, 0])
        B = np.zeros((9, 3))
        for j in range(3):
            B[j * 3 : j * 3 + 2, j] = [np.cos(a[j]), np.sin(a[j])]
        J = jac[:, :10]
        gains.append(J.T @ np.linalg.solve(J @ J.T + np.eye(9) * 1e-7, B))
        angle.append(a)
    return np.array(angle), np.array(gains)


class Servo(Trial):
    def __init__(self, mode="full", scale=1.0, pressure=0.04):
        super().__init__()
        self.mode = mode
        self.scale = scale
        self.pressure = pressure

    def offset(self, angles):
        if self.shape == "round" or self.mode == "blind":
            return np.zeros_like(angles)
        h, c = coefficients(self.shape)
        return (
            self.scale
            * self.radius
            * np.polynomial.chebyshev.chebval(np.cos(h * angles), c)
        )

    def reset(self, d, j, seed, lag=20, kind="cal", hint="predict", shape="round"):
        self.shape = shape
        self.radius = d * 0.0005
        self.yaw = np.random.default_rng(seed).uniform(-np.pi, np.pi)
        measured = signature(j) + np.random.default_rng(seed + 60000000).normal(
            size=(4, 2)
        ).mean(0) * [0.013, 0.003]
        k = classify(measured)
        self.theta, self.G = mapping(d, k)
        self.reference = ref(d, k, kind).copy()
        self.nom = self.reference["loop"]
        delta = self.offset(self.theta[:300] - self.yaw)
        self.reference["pre"] = self.reference["pre"] + np.einsum(
            "ijk,ik->ij", self.G[:300], delta
        )
        return super().reset(d, j, seed, lag, kind, hint, shape)

    def step(self, a, mode="policy"):
        e = self.e
        n = e.i - self.lag
        yaw = self.yaw + np.radians(
            e.x[n - 1, 41] + (self.lag * 18.25 / 180 if e.turn else 0)
        )
        future = yaw + np.arange(180)[:, None] * np.radians(18.25 / 180)
        if self.mode == "static":
            future = self.yaw
        dr = self.offset(self.theta[300:] - future)
        if self.mode not in ("passive", "blind") and e.turn:
            forces = e.x[n - 180 : n, 29:32]
            loads = np.quantile(forces, 0.65, axis=0)
            balance = np.clip(loads - loads.mean(), -0.45, 0.45)
            dr += self.pressure * 0.001 * balance
        e.loop = self.nom + np.einsum("ijk,ik->ij", self.G[300:], dr)
        return super().step(a, mode)
