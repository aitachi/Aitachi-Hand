"""Four independent controller interventions with a matched reference."""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cg import write
from nx_control import engine, shaped
from rx_control import SHAPES, Servo, mapping
from rx_eval import cases

OUT = Path(__file__).resolve().parent / "five"


class Candidate(Servo):
    def __init__(self, arms):
        super().__init__()
        self.arms = arms

    def run(self, case, pi=None):
        d, _j, _seed, _lag, _kind, _hint, shape = case
        e = engine(d) if shape == "round" else shaped(d, shape)
        previous = getattr(e, "adjust", None)
        self.correction = np.zeros((480, 10))
        self.integral = np.zeros((180, 3))
        self.last = np.zeros(3)
        self.loss = 0.0
        self.expected = 0.0
        e.adjust = self.adjust if "1" in self.arms or "2" in self.arms else None
        try:
            r = super().run(case, pi)
            x = e.x[: e.i]
            # First load loss after leaving stand; separate lift from exchange failures.
            loss = np.where((x[:, 29:32] > 0.001).sum(1) < 2)[0]
            loss = loss[loss >= r["launch"]]
            r["first_loss"] = int(loss[0]) if len(loss) else None
            r["lift_height_mm"] = float((x[299, 18] - 0.18) * 1000)
            return r
        finally:
            e.adjust = previous

    def adjust(self, e, i, q):
        if e.i >= 3900:
            return q
        pre = e.i < 300
        ix = e.i if pre else 300 + i
        if i % 18 == 0:
            sl = slice(ix, min(ix + 18, 300 if pre else 480))
            a = self.theta[sl]
            n = e.i - self.lag
            t = np.arange(len(a))[:, None]
            speed = np.radians(18.25 / 180)
            yaw = (self.yaw + np.radians(e.x[n - 1, 41])) if n > 0 else self.yaw
            est = yaw + (0 if pre else (t + self.lag) * speed)
            initial = self.yaw if pre else self.cycle_yaw + (i + t) * speed
            dr = np.zeros_like(a)
            if "1" in self.arms:
                dr += self.offset(a - est) - self.offset(a - initial)
                dr = np.clip(dr, -0.00027, 0.00027)
            if "2" in self.arms:
                # Smooth boost during the handover window, taper to zero on the released finger.
                if pre:
                    support = np.clip((i + t) / 55, 0, 1)
                else:
                    phase = ((i + t) / 180 + np.arange(3) / 3) % 1
                    support = np.clip((abs(phase - 0.825) - 0.095) / 0.045, 0, 1)
                if self.shape == "hex":
                    risk = (1 - np.cos(6 * (a - est))) / 2
                    dr -= support * (0.000075 + 0.000085 * risk)
                elif not pre:
                    landing = np.clip(1 - abs((phase + 0.06) % 1 - 0.05) / 0.065, 0, 1)
                    dr -= 0.000045 * landing * support
            # Cross-fade changes at each update instead of stepping the actuator targets.
            w = np.clip((t + 1) / 5, 0, 1)
            dr = (1 - w) * self.last + w * dr
            self.last = dr[-1]
            self.correction[sl] = np.einsum("ijk,ik->ij", self.G[sl], dr)
        return q + self.correction[ix]

    def step(self, a, mode="policy"):
        e = self.e
        n = e.i - self.lag
        self.cycle_yaw = self.yaw + np.radians(
            e.x[n - 1, 41] + (self.lag * 18.25 / 180 if e.turn else 0)
        )
        nom = self.nom
        if e.turn and "3" in self.arms:
            # Phase-aligned, causal update: last full cycle except the unavailable lag tail.
            length = 180 - self.lag
            f = e.x[e.i - 180 : n, 29:32]
            phase = (np.arange(length)[:, None] / 180 + np.arange(3) / 3) % 1
            loaded = (phase < 0.69) | (phase > 0.96)
            error = np.where(loaded, np.clip(0.75 - f, -1.0, 0.6), 0.0)
            self.integral *= 0.55
            self.integral[:length] += 0.000055 * error
            self.integral = np.clip(self.integral, -0.000075, 0.000075)
            smoothed = sum(np.roll(self.integral, k, axis=0) for k in range(-4, 5)) / 9
            self.nom = nom - np.einsum("ijk,ik->ij", self.G[300:], smoothed)
        if e.turn and ("4" in self.arms or self.arms in ("stroke", "lift")):
            # Estimate travel loss and vertical drift rather than increasing force.
            advance = e.x[n - 1, 41] - e.x[n - 181, 41]
            drift = e.x[n - 181, 18] - e.x[n - 1, 18]
            self.loss = 0.65 * self.loss + 0.35 * np.clip(18.25 - advance, -1.2, 1.2)
            deficit = -float(self.o[2]) * 5
            stroke = np.clip(
                0.85 * self.loss + 0.38 * deficit / max(1, 20 - e.turn), -0.65, 1.4
            )
            up = np.clip(drift * 4800, -1.0, 2.0)
            if self.arms == "stroke":
                up = 0.0
            if self.arms == "lift":
                stroke = 0.0
            self.nom = self.nom + stroke * e.arc + up * e.rise
        try:
            return super().step(a, mode)
        finally:
            self.nom = nom


def run(task):
    arm, c = task
    return Candidate(arm).run(c)


def warm(ds):
    for d in ds:
        for j in range(5):
            mapping(d, j)
        for s in SHAPES[1:]:
            shaped(d, s)


def evaluate(arms, start, workers=16):
    ds = range(25, 32)
    OUT.mkdir(exist_ok=True)
    warm(ds)
    with Pool(workers) as p:
        for a in arms:
            data = p.map(run, [(a, c) for c in cases(ds, start)], chunksize=1)
            write(OUT / f"{start}_{a}.json", data)
            print(
                a,
                [sum(r["ok"] for r in data if r["case"][-1] == s) for s in SHAPES],
                flush=True,
            )


if __name__ == "__main__":
    evaluate(sys.argv[2:], int(sys.argv[1]))
