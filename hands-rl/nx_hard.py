from nx_search import OUT, Pool, job, np, write

if __name__ == "__main__":
    rng = np.random.default_rng(41)
    with Pool(12, maxtasksperchild=15) as p:
        for d in [30, 31]:
            tasks = [
                (d, 3, v.tolist(), 4)
                for v in rng.uniform(
                    [1, -3, -3, -0.7, 3.7], [8, 4, 3, 1.1, 6.4], (120, 5)
                )
            ]
            h = [
                [s, v, r]
                for (_, _, v, _), (s, r) in zip(tasks, p.map(job, tasks, chunksize=1))
            ]
            print(d, max(h, key=lambda a: a[0])[:2], flush=True)
            write(OUT / f"hard_{d}.json", h)
