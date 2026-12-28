"""Independent perturbations for contact compliance screening."""

from multiprocessing import Pool

import pybullet as p

from cg import read, write
from gx import OUT, PolicyTrial, prepare
from gx_contact import replay
from gx_eval import cases


def run(case):
    if not p.isConnected():
        p.connect(p.DIRECT)
    t = PolicyTrial("4")
    source = t.run(case)
    gains = read(OUT / "rig.json")["gains"]
    return [case, source, *[replay(t.e, case, gains, k) for k in (0, 3000, 12000)]]


if __name__ == "__main__":
    ds = [25, 26, 28, 30, 31]
    shapes = ["round", "oval", "fillet90", "fillet65", "hex"]
    prepare(ds, shapes)
    with Pool(16) as pool:
        rows = pool.map(
            run,
            [
                (d, j, s + 6000000, l, k, h, a)
                for d, j, s, l, k, h, a in cases(ds)
                if a in shapes and j in [0, 3]
            ],
            chunksize=1,
        )
    write(OUT / "soft.json", rows)
    print([sum(row[i]["ok"] for row in rows) for i in [1, 2, 3, 4]])
