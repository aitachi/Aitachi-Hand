"""Frozen reference plans, delayed output feedback and bounded PPO."""

from functools import lru_cache

import numpy as np

import bare
from cg import POSES, Engine, read
from cg_core import FRICTION
from nx_probe import probe
from nx_search import BASE, OUT, make


@lru_cache(None)
def sense(j, seed, noise=1):
    x = signature(j) + np.random.default_rng(seed + 60000000).normal(size=2) * [
        0.013 * noise,
        0.003 * noise,
    ]
    values = []
    for f in sorted(OUT.glob("fit_*.json")):
        r = read(f)
        values.append(np.array(r["w"]) @ np.r_[(x - r["mean"]) / r["std"], 1])
    pred = np.mean(values, 0) * [0.16, 0.001] + [1.1, 0.00225]
    k = int(np.argmin(np.linalg.norm((pred - FRICTION) / [0.013, 0.00008], axis=1)))
    return k, pred


@lru_cache(None)
def signature(j):
    return probe(*FRICTION[j])


@lru_cache(None)
def plan(d, j, kind):
    if kind == "robust":
        return read(OUT / "robust.json")[f"{d}_{j}"]
    if kind == "unseen":
        if d % 2:
            a, b = (26, 28) if d < 28 else (28, 30)
            u, v = [np.array(plan(k, j, "robust")) for k in (a, b)]
            return (u + (v - u) * ((d - a) / 2)).tolist()
        return plan(d, j, "robust")
    if kind == "brake":
        return plan(d, j, "cal")
    if kind == "pool":
        return read(OUT / "pooled.json")[f"{d}_{j}"]
    if kind == "grid":
        return [*POSES[BASE[d - 25][j]], 0, 6.5]
    if kind == "transfer" and d % 2:
        a, b = (26, 28) if d < 28 else (28, 30)
        u, v = [np.array(plan(k, j, "cal")) for k in (a, b)]
        return (u + (v - u) * ((d - a) / 2)).tolist()
    return read(OUT / "design.json")[f"{d}_{j}"]


KEYS = ("pre", "loop", "shifts", "rise", "arc", "local", "pinch_gain")


@lru_cache(None)
def engine(d):
    return Engine(d, 14)


@lru_cache(None)
def ref(d, j, kind):
    v = plan(d, j, kind)
    e = make(d, j, v)
    return {k: getattr(e, k) for k in KEYS}


class Trial:
    def __init__(self, fixture=None, reference=None, stop=None):
        self.fixture = fixture
        self.reference = reference
        self.stop = stop

    def reset(self, d, j, seed, lag=0, kind="cal", hint="estimate", shape="round"):
        self.lag = lag // 2
        self.k, self.pred = sense(j, seed, 4 if hint == "noisy" else 1)
        self.predict = hint == "predict"
        if hint in ("match", "predict", "single"):
            count = 1 if hint == "single" else 4
            x = signature(j) + np.random.default_rng(seed + 60000000).normal(
                size=(count, 2)
            ).mean(0) * [0.013, 0.003]
            self.k = classify(x)
            self.pred = np.array(FRICTION[self.k])
        if hint == "oracle":
            self.k = j
        if hint == "default":
            self.k = 0
        brake = kind == "brake"
        if brake:
            kind = "cal"
        self.v = plan(d, self.k, kind) if self.fixture is None else self.fixture
        e = self.e = engine(d) if shape == "round" else shaped(d, shape)
        e.hold_index, e.brake_steps, e.smooth = self.stop or (
            read(OUT / "stop.json")[f"{d}_{self.k}"] if brake else (6, 32, False)
        )
        vars(e).update(self.reference or ref(d, self.k, kind))
        e.m.body("stage").pos[:] = (
            np.array(bare.OFFSET) + np.array(self.v[:3]) * 0.001 + [0, 0, 0.18]
        )
        e.configure(e.pose, *FRICTION[j])
        e.reset(seed, jitter=0.00065, error=0.00018)
        self.start = e.x[299 - self.lag, 41]
        return self.observe()

    def observe(self):
        e = self.e
        n = e.i - self.lag
        r = e.x[n - 1]
        mu, rho = FRICTION[self.k]
        self.reserve = np.sort(e.x[n - 180 : n, 29:32], axis=1)[:, 1].min()
        self.o = np.clip(
            [
                e.turn / 20,
                (r[18] - 0.186) * 500,
                (r[41] - self.start - e.turn * 18.25) / 5,
                *((r[16:18] + e.error) * 2000),
                *(r[20:22] * 10),
                *r[29:32],
                (e.diameter - 28) / 3,
                (mu - 1.1) * 10,
                (rho - 0.002) * 1000,
                self.lag / 50,
                self.reserve,
                self.v[3],
            ],
            -3,
            3,
        ).astype("f")
        if self.predict and e.turn:
            self.o[2] = np.clip(self.o[2] + self.lag * 18.25 / (180 * 5), -3, 3)
        return self.o

    def step(self, a, mode="policy"):
        e = self.e
        o = self.o
        base = np.array([-0.35 * o[1], 0, -1.45 * o[2] + 0.43 * o[12]], float)
        gain = np.clip(self.reserve / 0.3, 0.15, 1.0) * (
            0.4 if e.turn in (0, 18, 19) else 1.0
        )
        u = base + np.clip(a, -1, 1) * [0.25, 0.5, 0.35] * (
            1 if mode == "open" else gain
        )
        if mode == "fixed":
            u = np.zeros(3)
        _, reward, done = e.step(np.clip(u, -1, 1))
        reward -= 0.03 * np.sum(np.square(a))
        if done:
            reward += 12 * e.result["ok"]
        return self.observe(), float(reward), done

    def run(self, case, pi=None, mode="policy"):
        o = self.reset(*case)
        for _ in range(20):
            o, _, done = self.step(pi(o) if pi else np.zeros(3), mode)
            if done:
                break
        return dict(case=case, k=self.k, pred=self.pred.tolist(), **self.e.result)


@lru_cache(None)
def shaped(d, shape):
    if shape.startswith("fillet"):
        return make_profile(d, fillet(int(shape[6:]) / 100))
    n = {"oval": 64, "mild": 64, "hex": 6, "polygon": 64}[shape]
    theta = np.arange(n) * 2 * np.pi / n
    profile = np.c_[
        np.cos(theta),
        np.sin(theta) * (0.96 if shape == "oval" else 0.99 if shape == "mild" else 1),
    ]
    return make_profile(d, profile)


def fillet(r):
    if not 0 < r < 1:
        raise ValueError(r)
    a = np.arange(6)[:, None] * np.pi / 3
    b = a + np.linspace(-np.pi / 6, np.pi / 6, 13)
    return np.stack(
        [(1 - r) * np.cos(a) + r * np.cos(b), (1 - r) * np.sin(a) + r * np.sin(b)],
        axis=-1,
    ).reshape(-1, 2)


def make_profile(d, profile):
    import copy

    import mujoco as mj

    import cg

    e = copy.copy(engine(d))
    e.m, e.t, e.a = cg.plant(d, 14, profile)
    mesh = e.m.geom_dataid[e.m.geom("wall").id]
    first = e.m.mesh_vertadr[mesh]
    xyz = e.m.mesh_vert[first : first + e.m.mesh_vertnum[mesh]]
    np.testing.assert_allclose(
        np.linalg.norm(xyz, axis=1).max(), np.hypot(0.006, d * 0.0005), atol=1.0e-7
    )
    e.d = mj.MjData(e.m)
    e.lid = e.m.body("lid").id
    e.tray = e.m.geom("stand").id
    e.ids = e.t + [e.m.geom("wall").id, e.tray]
    return e


def classify(x):
    library = np.array([signature(i) for i in range(5)])
    return int(np.argmin(np.linalg.norm((x - library) / [0.013, 0.003], axis=1)))
