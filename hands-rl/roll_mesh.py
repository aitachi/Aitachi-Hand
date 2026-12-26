"""Windows diagnostic only. Exchange compiled polygon metadata, never vertices."""

from multiprocessing import Pool

import mujoco as mj
import numpy as np

import bare
from roll_diag import OUT, Engine, play, save


def trial(mode):
    e = bare.Engine() if mode == "legacy" else Engine()
    linux = mj.MjModel.from_binary_path(str(OUT / "reference.mjb"))
    assert np.array_equal(linux.mesh_vert, e.m.mesh_vert)
    assert np.array_equal(linux.mesh_face, e.m.mesh_face)
    for k in dir(linux):
        if k.startswith("mesh_poly"):
            getattr(e.m, k)[:] = getattr(linux, k)
    save(f"mesh_{mode}", [play(e, s) for s in range(190000, 190048)])


if __name__ == "__main__":
    with Pool(2) as p:
        p.map(trial, ["legacy", "current"])
