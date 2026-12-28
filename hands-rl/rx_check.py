"""Confirm on new placements, without re-ranking."""

from rx_feed import OUT, Pool, job, model, read, write

if __name__ == "__main__":
    model(30)
    vs = [v for d, v, r in read(OUT / "feed.json") if r["ok"] and d == 30]
    with Pool(12) as p:
        data = [p.map(job, [(30, v, 23600000 + i) for i in range(40)]) for v in vs]
    write(OUT / "lowcheck.json", data)
    print([sum(r["ok"] for d, v, r in rows) for rows in data])
