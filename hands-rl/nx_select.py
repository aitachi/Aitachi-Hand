"""Robust reselection on new calibration offsets, frozen before confirmation."""

from cg import read
from cg_core import quality
from nx_control import KEYS, OUT, Trial, engine
from nx_search import Pool, make, write


def validate(job):
    d, j, v = job
    e = make(d, j, v)
    reference = {k: getattr(e, k) for k in KEYS}
    rows = [
        Trial(fixture=v, reference=reference).run(
            (d, j, 1930000 + 100 * d + 10 * j + i, 20, "cal", "oracle")
        )
        for i in range(6)
    ]
    return [sum(map(quality, rows)), v, rows]


if __name__ == "__main__":
    jobs = []
    for d in range(25, 32):
        engine(d)
        for j in range(5):
            h = read(OUT / f"search_{d}_{j}.json")
            if d >= 30 and j == 3:
                h += read(OUT / f"hard_{d}.json")
            poses = []
            for _, v, _ in sorted(h, key=lambda a: a[0], reverse=True):
                if v not in poses:
                    poses.append(v)
                if len(poses) == 4:
                    break
            jobs.extend((d, j, v) for v in poses)
    with Pool(15, maxtasksperchild=8) as p:
        data = p.map(validate, jobs, chunksize=1)
    groups = {
        f"{d}_{j}": data[i : i + 4] for i, (d, j, _) in enumerate(jobs) if i % 4 == 0
    }
    write(OUT / "validation.json", groups)
    write(
        OUT / "robust.json",
        {k: max(h, key=lambda a: a[0])[1] for k, h in groups.items()},
    )
    print(
        sum(
            sum(r["ok"] for r in max(h, key=lambda a: a[0])[2]) for h in groups.values()
        )
    )
