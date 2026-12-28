"""External offset replication using frozen settings."""

from cg import read
from five_cross import OUT, SHAPES, Pool, cases, mapping, shaped, work, write

if __name__ == "__main__":
    chosen = read(OUT / "development.json")["choices"]
    for d in range(25, 32):
        for j in range(5):
            mapping(d, j)
        for s in SHAPES[1:]:
            shaped(d, s)
    with Pool(12) as pool:
        jobs = [(c, [0, chosen[c[1]]]) for c in cases(range(25, 32), 33000000)]
        rows = pool.map(work, jobs, chunksize=1)
        write(OUT / "retest.json", rows)
        print(len(rows), flush=True)
