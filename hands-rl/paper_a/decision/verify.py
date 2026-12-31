"""Validate the review chain, per-arm records and independent reconstruction."""

import csv, hashlib, json
import numpy as np
from pathlib import Path
from scipy.stats import t
from stats import read


def rows(p):
    return list(csv.DictReader(open(p, encoding="utf8")))


ledger = [json.loads(s) for s in Path("ledger.jsonl").read_text("utf8").splitlines()]
assert len(ledger) == 20
seeds = set()
steps = 0
rollouts = 0
for i, z in enumerate(ledger, 1):
    assert z["round"] == i
    if i > 1:
        assert ledger[i - 2]["time"] < z["time"]
    for f, h in z.items():
        if "." in f:
            if f == "solver.py" and i <= 17:
                f = "solver_r%02d.py" % max(j for j in [2, 3, 6, 9, 12, 15] if j <= i)
            b = Path(f).read_bytes().replace(b"\r\n", b"\n")
            assert hashlib.sha256(b).hexdigest() == h, (i, f)
    if i == 1:
        continue
    c, n, a = read(i)
    ns = c.get("seeds", 16)
    with np.load(f"r{i:02}.npz") as w:
        for task in c["tasks"]:
            weights = w[task]
            choices = w[task + "_choices"]
            assert np.isfinite(weights).all() and np.isfinite(choices).all()
            assert weights.shape == (12, ns, 16, len(n))
            assert choices.shape == (12, ns, 3, len(n) - 4)
            assert np.allclose(choices.sum(2), 1, atol=1e-5)
            assert np.allclose(
                weights[:, :, :, 1:4] @ choices, weights[:, :, :, 4:], atol=2e-5
            )
    if i >= 3:
        assert np.allclose(a[:, :, 0, :], a[:, :, 3, :], atol=1e-5)
    ids = set(int(r["seed"]) for r in rows(f"r{i:02}.csv"))
    assert not ids & seeds and len(ids) == len(c["tasks"]) * ns
    seeds.update(ids)
    steps += len(ids) * 12 * c.get("n", 2048)
    rollouts += len(ids) * c.get("eval", 512)
print(
    "Independent fitted task-seeds, sampled steps, paired test trajectories",
    len(seeds),
    steps,
    rollouts,
)
print("Deep environment steps", sum(int(r["steps"]) for r in rows("r01.csv")))
data = {
    (r["task"], int(r["seed"]) % 1000, r["arm"]): float(r["return"])
    for r in rows("r20.csv")
}
tasks = rows("tasks.csv")
for row in rows("primary.csv"):
    ref = row["ref"]
    group = tasks[:7] if row["group"] == "familiar" else tasks[7:]
    diff = []
    for i in range(96):
        ds = []
        for task in group:
            k = task["task"]
            arm = task["fixed"] if ref == "fixed" else ref
            ds.append(data[k, i, "veto"] - data[k, i, arm])
        diff.append(np.mean(ds))
    low, high = t.interval(
        1 - 0.05 / 6, 95, loc=np.mean(diff), scale=np.std(diff, ddof=1) / np.sqrt(96)
    )
    assert np.allclose(
        [low, high, np.mean(diff)], [float(row[k]) for k in ["low", "high", "diff"]]
    )
print("PASS 20 reviews, coefficients, 6 locked intervals")
