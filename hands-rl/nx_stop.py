from multiprocessing import Pool

from cg import write
from nx_control import OUT, Trial, engine, ref

OPTIONS = [(6, 32, False), (0, 18, True), (3, 18, True), (6, 18, True), (5, 36, True)]


def test(t):
    d, j, i = t
    rows = [
        Trial(stop=OPTIONS[i]).run(
            (d, j, 4000000 + 100 * d + j * 10 + k, 20, "brake", "match")
        )
        for k in range(3)
    ]
    return [
        sum(
            float(r["ok"])
            - 0.12 * min(3, r["speed"] / 0.1 + r["slip"] / 0.003)
            - 0.01 * min(10, abs(r["spin"] - 365))
            for r in rows
        ),
        OPTIONS[i],
        rows,
    ]


if __name__ == "__main__":
    tasks = []
    for d in range(25, 32):
        engine(d)
        for j in range(5):
            ref(d, j, "cal")
            tasks.extend((d, j, i) for i in range(len(OPTIONS)))
    with Pool(12) as pool:
        rows = pool.map(test, tasks, chunksize=1)
    table = {
        f"{d}_{j}": rows[i : i + len(OPTIONS)]
        for i, (d, j, k) in enumerate(tasks)
        if k == 0
    }
    write(OUT / "brakes.json", table)
    write(
        OUT / "stop.json",
        {k: max(group, key=lambda a: a[0])[1] for k, group in table.items()},
    )
    print(
        [
            sum(r["ok"] for group in table.values() for r in group[i][2])
            for i in range(len(OPTIONS))
        ]
    )
