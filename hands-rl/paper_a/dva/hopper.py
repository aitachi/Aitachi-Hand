import numpy as np, csv, itertools
from scipy.stats import t

rows = []
for i in range(38110, 38122):
    vals = []
    for arm in ["plain", "weighted"]:
        stem = f"repeat/{arm}_hopper_ppo_{i}"
        with np.load(stem + ".npz") as r, np.load(stem + "_weights.npz") as w:
            assert int(r["steps"]) == 600064 and int(r["loss_calls"]) == (
                7032 if arm == "weighted" else 0
            )
            assert all(
                np.isfinite(x).all() for x in list(w.values()) + list(r.values())
            )
            a = r["cases"]
            assert a.shape == (64, 7)
            vals.append([a[:, 0].mean(), (a[:, 1] >= 1000).mean(), float(r["seconds"])])
    (p, s, b), (q, u, c) = vals
    rows.append([i, p, q, q - p, s, u, b, c])
with open("hopper.csv", "w", newline="") as out:
    f = csv.writer(out)
    f.writerow(
        "seed plain weighted diff plain_survival weighted_survival plain_seconds weighted_seconds".split()
    )
    f.writerows(rows)
x = np.array(rows)
d = x[:, 3]
print(
    x.mean(0),
    (d > 0).sum(),
    t.interval(0.95, 11, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(12)),
    np.mean(
        abs(np.array(list(itertools.product([-1, 1], repeat=12))) @ d)
        >= abs(d.sum()) - 1e-8
    ),
)
