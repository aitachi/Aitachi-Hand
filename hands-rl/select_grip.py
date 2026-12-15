"""Choose one common warm start on development cases, before policy training."""

from high_grip import *
from pathlib import Path
import multiprocessing as mp
import json

root = Path(__file__).parent / "grip"


def test(p):
    e = AitachiCoinV2(palm_mu=1.2)
    e.max_steps = 300
    trials = [rollout(e, p, k, 300) for k in range(1000, 1012)]
    success = sum(t["success"] for t in trials)
    short = sum(t["success"] and t["steps"] <= 150 for t in trials)
    score = sum(t["reward"] for t in trials) / len(trials)
    return dict(
        p=p, score=score, n6=success, n3=short, steps=[r["steps"] for r in trials]
    )


if __name__ == "__main__":
    choices = []
    for file in ("pilot", "fast"):
        rows = [
            json.loads(l) for l in (root / f"{file}.jsonl").read_text().splitlines()
        ]
        for row in sorted(rows, key=lambda r: r["best"]["reward"], reverse=True)[:4]:
            choices.extend([row["p"], row["mean"]])
        choices.append(rows[-1]["mean"])
    with mp.Pool(6) as pool:
        results = pool.map(test, choices)
    best = max(results, key=lambda r: r["score"])
    (root / "prior.json").write_text(json.dumps(best["p"]))
    (root / "validation.json").write_text(json.dumps(results, indent=1))
    print([(round(r["score"], 2), r["n6"], r["n3"]) for r in results])
    print(best)
