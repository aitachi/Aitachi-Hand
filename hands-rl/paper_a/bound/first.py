"""Post-lock diagnostic on fresh ORCA seeds: query at grasp, same pose and thresholds."""

import json
from multiprocessing import Pool

from hand import job


def first(key):
    return job(key, start=0)


if __name__ == "__main__":
    cases = [
        (s, k, i, j)
        for s in (77, 88, 99, 110)
        for k in ("round", "mild", "hex")
        for i in range(2)
        for j in range(6)
    ]
    with Pool(2) as pool, open("runs/first.jsonl", "x") as f:
        for row in pool.imap(first, cases):
            f.write(json.dumps(row, default=lambda x: x.item()) + "\n")
            f.flush()
