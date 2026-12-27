import sys
from functools import lru_cache
from multiprocessing import Pool

from cg import write
from cg_core import actor
from nx_control import OUT, Trial, engine, ref, shaped


@lru_cache(None)
def policy(seed):
    return actor(OUT / f"pi_{seed}.npz") if seed else None


def one(task):
    case, seed, mode = task
    return Trial().run(case, policy(seed), mode)


def evaluate(tag, ds, arms, n=6, start=920000, indices=range(5)):
    tasks = {}
    for name, seed, lag, kind, hint, shape, mode in arms:
        tasks[name] = [
            ((d, j, start + d * 100 + j * 10 + i, lag, kind, hint, shape), seed, mode)
            for d in ds
            for j in indices
            for i in range(n)
        ]
    for d in ds:
        engine(d)
        for shape in {a[5] for a in arms} - {"round"}:
            shaped(d, shape)
        for kind in sorted({a[3] for a in arms}):
            for j in range(5):
                ref(d, j, "cal" if kind == "brake" else kind)
    with Pool(16) as p:
        for name, t in tasks.items():
            rows = p.map(one, t, chunksize=2)
            write(OUT / f"{tag}_{name}.json", rows)
            print(tag, name, sum(r["ok"] for r in rows), len(rows), flush=True)


def arm(
    name, seed=0, lag=20, kind="cal", hint="estimate", shape="round", mode="policy"
):
    return name, seed, lag, kind, hint, shape, mode


if __name__ == "__main__":
    tag = sys.argv[1]
    all_d = range(25, 32)
    test = [25, 27, 29, 31]
    if tag == "base":
        evaluate(
            tag,
            all_d,
            [
                arm("fb"),
                arm("fixed", mode="fixed"),
                arm("grid", kind="grid"),
                arm("oracle", hint="oracle"),
                arm("blind", hint="default"),
                arm("noisy", hint="noisy"),
            ]
            + [arm(f"d{l}", lag=l) for l in [0, 60, 100]],
        )
    if tag == "ppo":
        evaluate(
            tag,
            all_d,
            [arm(str(s), s) for s in [11, 22, 33, 44, 55]]
            + [arm("open", 11, mode="open")]
            + [arm(f"d{l}", 11, l) for l in [0, 60, 100]],
        )
    if tag == "zero":
        evaluate(
            tag,
            test,
            [arm(str(s), s, kind="transfer") for s in [0, 11, 22, 33, 44, 55]],
        )
    if tag == "shape":
        evaluate(
            tag,
            test,
            [
                arm(f"{shape}{s}", s, shape=shape)
                for shape in ["polygon", "oval", "hex", "mild"]
                for s in [0, 11]
            ],
            3,
        )
