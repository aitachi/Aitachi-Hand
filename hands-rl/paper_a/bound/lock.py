"""Lock once using the published order. No held-out data are read."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from decision import R, write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection():
    ranks = []
    audit = []
    for i in range(1, 21):
        assert (R / f"review{i}.md").exists()
        with open(R / f"score{i}.csv") as f:
            rows = list(csv.DictReader(f))
        r = rows[0]
        floor = min(
            0.0, *(float(row[k]) for row in rows[:6] for k in ["net", "success"])
        )
        with np.load(R / f"fit{i}.npz") as d:
            assert np.all(d["seed"] == 8100 + i)
            meta = json.loads(str(d["meta"]))
            assert meta["width"] == 6144 and meta["steps"] == 188743680
            assert np.max(d["kl"]) <= 0.010001
            change = (d["curve"][:, -1] - d["curve"][:, 0]).reshape(5, -1).mean(-1)
        ranks.append((floor, float(r["skip"]), float(r["net"]), -i))
        audit.append(
            dict(
                round=i,
                floor=floor,
                **meta,
                **r,
                **{f"delta_{j}": x for j, x in enumerate(change)},
            )
        )
    write("rounds.csv", audit)
    return -max(ranks)[-1]


if __name__ == "__main__":
    i = selection()
    files = [
        R / f"table{i}.npy",
        R / f"config{i}.json",
        Path("decision.py"),
        Path("protocol.md"),
        Path("transfer.md"),
        R / "hand.jsonl",
    ]
    lock = {"winner": i, "checks": {p.as_posix(): digest(p) for p in files}}
    print(lock)
    with open("lock.json", "x") as f:
        json.dump(lock, f, indent=2)
