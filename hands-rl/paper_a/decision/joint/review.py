import sys, json, hashlib
from pathlib import Path
import numpy as np

r = int(sys.argv[1])
p = Path(f"r{r:02}")
cfg = json.loads((p / "plan.json").read_text())
s = cfg.get("seeds", 4)
results = {}
for alg in cfg.get("algs", ["ppo", "sac", "td3"]):
    z = json.loads((p / (alg + ".json")).read_text())
    assert z["steps"] >= 600000 and (p / (alg + ".pt")).exists()
    m = {k: np.asarray(v).reshape(2, 2, s, 3) for k, v in z["eval"].items()}
    score = m["valid"][..., 0] + 0.1 * m["valid"][..., 1]
    pick = score.argmax(1)

    def select(a):
        return a[np.arange(2)[:, None], pick, np.arange(s)]

    tests = {k: select(v) for k, v in m.items() if k != "valid"}
    delta = {k: v[1] - v[0] for k, v in tests.items()}
    d = np.mean(list(delta.values()), 0)
    assert np.isfinite(d).all()
    results[alg] = dict(
        mean=d.mean(0).tolist(),
        se=(d.std(0, ddof=1) / np.sqrt(s)).tolist(),
        wins=int((d[:, 0] > 0).sum()),
        pick=pick.tolist(),
        paired=d.tolist(),
        tasks={k: v.mean(0).tolist() for k, v in delta.items()},
    )
    if len(sys.argv) == 2:
        print(
            alg,
            *np.round(d.mean(0), 5),
            "+-",
            round(results[alg]["se"][0], 5),
            results[alg]["wins"],
            "tasks",
            np.round([v[:, 0].mean() for v in delta.values()], 4),
        )
summary = json.dumps(results, indent=1)
f = p / "stats.json"
if len(sys.argv) == 2:
    f.write_text(summary)
else:
    assert f.read_text() == summary and not (p / "review.json").exists()
    (p / "review.json").write_text(
        json.dumps(
            dict(
                next=sys.argv[2],
                assessment=json.loads(sys.argv[2])["reason"],
                sha256=hashlib.sha256(summary.encode()).hexdigest(),
            )
        )
    )
