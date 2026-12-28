"""Paired disjoint cross-engine panel."""

import gx_contact
from hx_limit import OUT, Adaptive, Force, Pool, engine, p, prepare, shaped, write


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    out = [c, Force().run(c)]
    original = gx_contact.FRICTION
    try:
        for soft, rho in [(0, 0.002), (0, 0.0), (1000, 0.002), (1000, 0.0)]:
            # Mechanism check only. Never score zero rolling as benchmark physics.
            base = gx_contact.FRICTION
            gx_contact.FRICTION = tuple((mu, rho) for mu, _ in base)
            e.backend = Adaptive(c, 0.16)
            e.backend.soft = soft
            out.append(Force().run(c))
    finally:
        gx_contact.FRICTION = original
        e.backend = None
    return out


if __name__ == "__main__":
    ds = [26, 28, 30]
    shapes = ["round", "fillet90", "hex"]
    prepare(ds, shapes)
    tasks = [
        (d, j, 104000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in ds
        for j in [0, 3]
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(5) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    write(OUT / "mechanism.json", rows)
    print([sum(r[k]["ok"] for r in rows) for k in [1, 2, 3, 4, 5]])
