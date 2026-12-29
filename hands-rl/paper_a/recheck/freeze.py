import csv
import hashlib
import json
from pathlib import Path

from world import R


def select():
    scores = []
    records = []
    for i in range(1, 21):
        f = json.loads((R / f"fit{i}.json").read_text())
        assert (R / f"review{i}.md").exists()
        r = f["rows"]
        margin = min(
            min(row["net"], row["succ"], 1 - row["reads"])
            for row in [r["all"], r["ppo"], r["a2c"]]
        )
        valid = all(
            row["net"] > 0 and row["succ"] >= 0 and row["reads"] < 1
            for row in [r["all"], r["ppo"], r["a2c"]]
        )
        scores.append((valid, min(0, margin), r["all"]["net"], -i))
        records.append(
            {
                "i": i,
                "eligible": valid,
                **r["all"],
                "gpu_pct": f["meta"]["avg"],
                "seconds": f["meta"]["seconds"],
                "training_size": f["meta"]["n"],
            }
        )
    return -max(scores)[-1], records


def digest(p):
    b = p.read_bytes()
    return hashlib.sha256(
        b if p.suffix == ".npz" else b.replace(b"\r\n", b"\n")
    ).hexdigest()


if __name__ == "__main__":
    i, r = select()
    print(i)
    with open("rounds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, r[0], lineterminator="\n")
        w.writeheader()
        w.writerows(r)
    files = [
        R / f"fit{i}.json",
        R / f"actor{i}.npz",
        Path("protocol.md"),
        Path("world.py"),
        Path("agent.py"),
    ]
    with open("lock.json", "x") as f:
        json.dump(
            {"winner": i, "hashes": {p.as_posix(): digest(p) for p in files}},
            f,
            indent=2,
        )
