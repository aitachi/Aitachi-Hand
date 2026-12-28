"""Paired disjoint cross-engine panel."""

from hx_limit import OUT, Adaptive, Force, Pool, engine, p, prepare, shaped, write


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    out = [c, Force().run(c)]
    try:
        for soft in (0, 1000, 3000):
            e.backend = Adaptive(c, 0.16)
            e.backend.soft = soft
            out.append(Force().run(c))
    finally:
        e.backend = None
    return out


if __name__ == "__main__":
    ds = [26, 28, 30]
    shapes = ["round", "fillet90", "hex"]
    prepare(ds, shapes)
    tasks = [
        (d, j, 103000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in ds
        for j in [0, 3]
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(5) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    write(OUT / "compliance.json", rows)
    print([sum(r[k]["ok"] for r in rows) for k in [1, 2, 3, 4]])
