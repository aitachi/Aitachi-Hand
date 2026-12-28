"""Fresh replication of stroke and vertical correction, plus frozen PPO."""

from five import OUT, Candidate, Pool, cases, warm, write
from rx_eval import policy


def run(job):
    name, c = job
    return Candidate(name.split("_")[0]).run(c, policy(11) if "_" in name else None)


if __name__ == "__main__":
    warm(range(25, 32))
    with Pool(16) as pool:
        for a in ["0", "4", "stroke", "lift", "0_ppo", "4_ppo"]:
            rows = pool.map(
                run, [(a, c) for c in cases(range(25, 32), 35000000)], chunksize=2
            )
            write(OUT / f"35000000_{a}.json", rows)
            print(a, sum(r["ok"] for r in rows), flush=True)
