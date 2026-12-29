"""Conditional error and amortized cost, no refitting on target evaluations."""

import numpy as np
from analyze import SD, TASKS, bins, compare, evaluate, fit, load, write

z, y = load()
v, k, u = evaluate(z, y, 0, 2, 0.01)
rows = []
for t, name in enumerate(TASKS):
    q, _, n = fit(z, y, t, 2)
    for i in range(4):
        mask = bins(z[t, 3:13]) == i
        pred = q[i] - [0, 0, 0.01]
        measured = y[t, 3:13, :3].transpose(0, 2, 1)[mask].mean(0) - [0, 0, 0.01]
        pick = pred.argmax()
        regret = measured.max() - measured[pick]
        err = abs(pred - measured).max()
        assert regret <= 2 * err + 1e-12
        rows.append(
            {
                "task": name,
                "bin": i,
                "n": int(mask.sum()),
                "chosen": int(pick),
                "obs_regret": regret,
                "max_error": err,
                "source_gap": np.sort(pred)[-1] - np.sort(pred)[-2],
                "target_read_advantage": measured[2] - measured[:2].max(),
                "source_read_advantage": pred[2] - pred[:2].max(),
            }
        )
write("transport", rows)
for d in [slice(64), slice(64, None), slice(None)]:
    print("net", d, {key: round(a[:, :, d].mean() * 100, 3) for key, a in v.items()})
print("raw exact early late", y[:, 3:13, [3, 8, 9]].mean((0, 1, 3)))
p = np.array([a["n"] for a in rows]) / 6400
print(
    "target regret and error",
    p @ [a["obs_regret"] for a in rows],
    p @ [a["max_error"] for a in rows],
)
rows = []
for j, label in enumerate(["small+", "small-", "large+", "large-", "all"]):
    ix = slice(32 * j, 32 * j + 32) if j < 4 else slice(None)
    row = {
        "shift": label,
        "keep": (k[:, :, ix] == 0).mean(),
        "reject_rate": (k[:, :, ix] == 1).mean(),
        "buy": (k[:, :, ix] == 2).mean(),
    }
    for key, a in v.items():
        row[key] = a[:, :, ix].mean()
    rows.append(row)
write("shifts", rows)
rows = []
for j, t in enumerate(TASKS + ["macro"]):
    sl = slice(j, j + 1) if j < 5 else slice(None)
    row = {"task": t}
    for name, idx in [("prior", 0), ("exact", 3), ("early", 8), ("late", 9)]:
        row[name] = y[sl, 3:13, idx].mean()
    for name, x1, x2 in [("timing", 8, 9), ("equiv", 0, 3)]:
        comp = compare(y[sl, 3:13, x1], y[sl, 3:13, x2])
        row.update(
            {
                name + "_" + a: comp[a]
                for a in ("delta", "lo90", "hi90", "p_equivalence")
            }
        )
    rows.append(row)
write("timing", rows)
# Scenario costs in units of one success per calibration rollout.
rows = []
for c in [0, 0.0001, 0.001, 0.01]:
    for h in [100, 1000, 10000, 100000]:
        rows.append(
            {
                "price_per_sim": c,
                "deployment": h,
                "calibration_debit": 2304 * c / h,
                "gate_net": v["gate"].mean() - 2304 * c / h,
                "strongest_fixed": max(
                    v[m].mean() for m in ("prior", "reject", "measure")
                ),
                "pilot_fee": SD,
            }
        )
write("amortization", rows)
