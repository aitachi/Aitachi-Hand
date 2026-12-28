"""Do corrections learned on the source side survive replay?"""

from cg import read
from five import Candidate, cases, warm
from five_cross import CONFIGS, OUT, Pool, p, replay, write
from rx_bullet import paths


def replay_corrected(c):
    t = Candidate("4")
    src = t.run(c)
    e = t.e
    q = paths(e)
    chosen = read_choice[c[1]]
    p.connect(p.DIRECT)
    try:
        r = {
            str(i): replay(e, c[1], c[2], q, CONFIGS[i], shape=c[-1])
            for i in sorted({0, chosen})
        }
    finally:
        p.disconnect()
    return {"src": src, "results": r}


if __name__ == "__main__":
    read_choice = read(OUT / "development.json")["choices"]
    warm(range(25, 32))
    with Pool(18) as pool:
        for start in [32000000, 33000000]:
            data = pool.map(replay_corrected, cases(range(25, 32), start), chunksize=1)
            write(OUT / f"joint_{start}.json", data)
            print(start, sum(v["results"]["0"]["ok"] for v in data), flush=True)
