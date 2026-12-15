"""Select on development seeds only. Evaluate a single frozen cycle on 100 new seeds."""

import json, sys
import multiprocessing as mp
import numpy as np
from four import ROOT, trial

if __name__ == "__main__":
    with mp.Pool(12) as pool:
        if "--select" in sys.argv:
            rows = [json.loads(line) for line in open("four.log")]
            assert len(rows) == 24
            candidates = [json.loads((ROOT / "four_start.json").read_text())] + [
                r[k] for r in rows for k in ("x", "mean")
            ]
            result = pool.map(
                trial,
                [
                    (np.array(x), seed, 180)
                    for x in candidates
                    for seed in range(5500, 5506)
                ],
                chunksize=1,
            )

            def merit(i):
                subset = result[6 * i : 6 * i + 6]
                return (
                    sum(r["success"] and r["steps"] <= 150 for r in subset),
                    sum(r["success"] for r in subset),
                    sum(r["score"] for r in subset),
                )

            index = max(range(len(candidates)), key=merit)
            print(index, merit(index), flush=True)
            (ROOT / "four_policy.json").write_text(json.dumps(candidates[index]))
        x = np.array(json.loads((ROOT / "four_policy.json").read_text()))
        results = pool.map(
            trial, [(x, s, 300) for s in range(41000, 41100)], chunksize=1
        )
        (ROOT / "four_eval.json").write_text(json.dumps(results, indent=1))
        for n in (150, 300):
            ok = [r for r in results if r["success"] and r["steps"] <= n]
            print(n, len(ok), len([r for r in ok if not r["air"]]), ok[:1])
