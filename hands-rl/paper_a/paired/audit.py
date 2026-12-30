import csv, json
from pathlib import Path
import numpy as np
from report_utils import paired

R = Path("runs")
for i in range(1, 21):
    f = R / f"fit{i}.json"
    r = R / f"review{i}.md"
    assert r.exists()
    z = json.load(open(f))
    assert z["i"] == i and np.isfinite(z["rows"]).all()
    assert np.load(R / f"net{i}.npz")["trace"].shape == (z["config"]["epochs"], 3)
for s in range(1, 13):
    for k in [0, 1, 8]:
        assert np.isfinite(np.load(R / f"rep{s}_{k}.npz")["trace"]).all()
for path in list(R.glob("panel*.npz")) + list(R.glob("arm*.npz")):
    z = np.load(path)
    assert np.isfinite(z["y"]).all()
    assert np.array_equal(z["ok"], z["y"] > np.exp(-0.04 / 0.06))
    assert not (z["new"][:, 1] >= 6).any()
    if path.stem in ["panel30", "panel31", "arm12"]:
        assert not (z["new"] & 2).any()
x = np.load(R / "counts.npy")
assert x.shape == (3, 64, 4, 2, 4, 10, 16)
assert (x[..., 0].sum(-1) == 65536).all()
a = list(csv.DictReader(open("decisions.csv")))
assert len(a) == 240 and max(float(r["risk"]) for r in a) <= 0.150000001
for j in range(3):
    for m in ("joint", "marginal"):
        assert (
            sum(float(v["q"]) > 0 for v in a if int(v["menu"]) == j and v["test"] == m)
            == [13, 21, 18][j]
        )
h = list(map(json.loads, open(R / "hand.jsonl")))
assert len(h) == 108 and not any(t["ok"] for t in h)
assert (
    len(set(tuple(t[k] for k in ("seed", "i", "j", "amp", "damping")) for t in h))
    == 108
)
b = [np.load(R / f"motor{i}.npz") for i in range(4)]
v = np.array([z["early"].astype(float).mean((0, 4)) * 100 for z in b])
rows = []
for j, m in np.ndindex(3, 2):
    for i, k in [(1, 0), (2, 0), (3, 0), (1, 2), (1, 3)]:
        assert np.array_equal(b[i]["hist"][:, 0], b[k]["hist"][:, 0])
        rows.append(
            dict(
                method=["ppo", "a2c", "trpo"][j],
                metric=["score", "success"][m],
                variant=i,
                base=k,
                **paired(v[i, m, j] - v[k, m, j]),
            )
        )
with open("solver.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for v in rows:
    if v["metric"] == "score":
        print(
            v["method"],
            v["variant"],
            v["base"],
            np.round([v["mean"], v["lo"], v["hi"], v["p"]], 5),
        )
