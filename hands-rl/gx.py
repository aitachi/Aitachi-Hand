"""New fillet geometries and portable deterministic policies."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from five import Candidate
from nx_control import shaped
from rx_control import mapping

OUT = Path(__file__).resolve().parent / "general"
SEEDS = (11, 22, 33)
TRAIN = ("round", "mild", "oval", "fillet95", "fillet80", "fillet50", "hex")
TEST = ("round", "polygon", "mild", "oval", "fillet90", "fillet65", "fillet30", "hex")


class PolicyTrial(Candidate):
    def offset(self, angles):
        if not self.shape.startswith("fillet"):
            return super().offset(angles)
        r = int(self.shape[6:]) * 0.01
        t = (angles + np.pi / 6) % (np.pi / 3) - np.pi / 6
        return self.radius * (
            (1 - r) * np.cos(t)
            + r * np.cos(t - np.rint(t * 36 / np.pi) * np.pi / 36)
            - 1
        )


def prepare(ds, shapes):
    for d in ds:
        for j in range(5):
            mapping(d, j)
        for s in shapes:
            if s != "round":
                shaped(d, s)


@lru_cache(None)
def actor(name, folder=None):
    if name == "zero":
        return None
    with np.load((folder or OUT) / f"{name}.npz") as f:
        w, b, v, c, u, z = f.values()
    if name.startswith(("sac", "td3")):
        return lambda x: np.tanh(
            u @ np.maximum(v @ np.maximum(w @ x + b, 0) + c, 0) + z
        )
    return lambda x: np.clip(u @ np.tanh(v @ np.tanh(w @ x + b) + c) + z, -1, 1)
