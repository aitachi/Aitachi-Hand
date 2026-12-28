"""Plan a cyclic release order using local face normals and a planar two-contact cone test."""

from itertools import permutations
from multiprocessing import Pool

import numpy as np

from cg import write
from cg_core import FRICTION
from gx import OUT, PolicyTrial, prepare


def delta(x):
    return np.arctan2(np.sin(x), np.cos(x))


def order_for(theta, yaw, mu, cone):
    # All 60 release events scored before launch. No dynamics or later observations.
    candidates = []
    for perm in permutations(range(3)):
        bearing = []
        normal = []
        event = np.arange(60)
        rot = yaw + np.radians((event + 0.5) * (18.25 / 3))
        phase = (np.array(perm)[None, :] + event[:, None]) % 3
        for j in range(3):
            a = theta[(phase[:, j] * 60 + 30 - 60 * j) % 180, j]
            bearing.append(a)
            normal.append(rot + (np.floor((a - rot) / (np.pi / 3)) + 0.5) * np.pi / 3)
        a = np.array(bearing).T
        n = np.array(normal).T
        p = np.exp(1j * a) / np.cos(delta(a - n))
        i = np.argsort(phase, axis=1)[:, :2]
        pair = np.take_along_axis(p, i, axis=1)
        axis = np.angle(pair[:, 1] - pair[:, 0])
        normals = np.take_along_axis(n, i, axis=1)
        deviation = np.maximum(
            abs(delta(axis - normals[:, 0] - np.pi)), abs(delta(axis - normals[:, 1]))
        )
        margin = np.arctan(mu) - deviation
        alignment = np.cos(normals[:, 0] - normals[:, 1])
        score = (
            (np.minimum(0, margin).mean() + 0.2 * margin[:3].min())
            if cone
            else -alignment.mean() - 0.2 * alignment[:3].max()
        )
        candidates.append((score, perm, float(margin.min()), int((margin < 0).sum())))
    return max(candidates, key=lambda a: a[0])


class Gait(PolicyTrial):
    def __init__(self, variant):
        super().__init__("4")
        self.variant = variant

    def reset(self, *args):
        o = super().reset(*args)
        e = self.e
        self.original = e.pairs
        self.choice = (0, (0, 1, 2), 0, 0)
        if "normal" in self.variant or "cone" in self.variant:
            self.choice = order_for(
                self.theta[300:], self.yaw, FRICTION[self.k][0], "cone" in self.variant
            )
        perm = np.array(self.choice[1])
        self.phase = (np.arange(180)[:, None] / 180 + perm / 3) % 1
        pairs = []
        for row in self.phase:
            k = np.argmax(row)
            pairs.append(
                (
                    e.t[(k + 1) % 3],
                    e.t[(k + 2) % 3],
                    np.clip((row[k] - 0.66) / 0.04, 0, 1),
                )
            )
        e.pairs = pairs
        self.theta = self.theta.copy()
        self.G = self.G.copy()
        self.nom = self.nom.copy()
        e.arc = e.arc.copy()
        e.rise = e.rise.copy()
        self.initial = self.nom[0].copy()
        for j, sl in enumerate([slice(4), slice(4, 7), slice(7, 10)]):
            shift = int(60 * (j - perm[j]))
            self.theta[300:, j] = np.roll(self.theta[300:, j], shift)
            self.G[300:, sl, :] = np.roll(self.G[300:, sl, :], shift, axis=0)
            for q in [self.nom, e.arc, e.rise]:
                q[:, sl] = np.roll(q[:, sl], shift, axis=0)
        return o

    def step(self, a, mode="policy"):
        b = self.nom
        if "touch" in self.variant:
            # End the free sweep earlier and preload the landing tip before the next release.
            w = np.clip(1 - np.abs(self.phase - 0.932) / 0.047, 0, 1)
            self.nom = b - np.einsum("ijk,ik->ij", self.G[300:], 0.00027 * w)
        if self.e.turn == 0:
            w = np.maximum(0, 1 - np.arange(180) / 20)
            self.nom = self.nom + w[:, None] * (self.initial - b[0])
        try:
            return super().step(a, mode)
        finally:
            self.nom = b

    def run(self, c):
        try:
            v = super().run(c)
            v["order"] = list(self.choice[1])
            v["margin"] = self.choice[2]
            v["unsafe_events"] = self.choice[3]
            return v
        finally:
            self.e.pairs = self.original


def task(job):
    variant, c = job
    return Gait(variant).run(c)


if __name__ == "__main__":
    ds = range(25, 32)
    prepare(ds, ["hex"])
    batch = [
        (d, j, 53000000 + 1000 * d + 10 * j + i, 20, "cal", "predict", "hex")
        for d in ds
        for j in range(5)
        for i in range(4)
    ]
    OUT.mkdir(exist_ok=True)
    with Pool(12) as p:
        for key in ["base", "normal", "cone", "touch", "cone_touch"]:
            rows = p.map(task, [(key, c) for c in batch], chunksize=1)
            write(OUT / f"order_{key}.json", rows)
            print(
                key,
                sum(r["ok"] for r in rows),
                max(r["spin"] for r in rows),
                flush=True,
            )
