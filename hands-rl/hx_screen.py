from itertools import product
from multiprocessing import Pool

from cg import write
from gx import prepare
from hx import OUT, Guard


def task(job):
    u, c = job
    g = Guard(*u[:3])
    g.low = u[3]
    r = g.run(c)
    return [
        r[k]
        for k in (
            "spin",
            "steps",
            "peak",
            "min_pairs",
            "upright",
            "ok",
            "blocked",
            "swaps",
        )
    ]


if __name__ == "__main__":
    prepare([28], ["hex"])
    OUT.mkdir(exist_ok=True)
    settings = list(
        product(
            [0.12, 0.26, 0.4, 0.6], [-0.06, 0, 0.06], [0, 0.03, 0.08], [0, 0.15, 0.35]
        )
    )
    cases = [(28, 0, 61000100 + i, 20, "cal", "predict", "hex") for i in range(12)]
    with Pool(16) as p:
        rows = p.map(task, [(u, c) for u in settings for c in cases], chunksize=2)
    write(OUT / "grid.json", [settings, cases, rows])
    print(max(r[0] for r in rows))
