"""Independent aggregation from the exported block ledger."""

from pathlib import Path
import csv
import numpy as np
from scipy.stats import t

root = Path(__file__).resolve().parent


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


b = {}
for row in read("blocks"):
    z = {k: float(v) for k, v in row.items()}
    i, s, r = z["block"], z["source"], z["target"]
    assert s != r and (i, s, r) not in b
    assert z["paid"] == z["pilot_high"] // 2
    assert z["open"] == (z["estimate"] > 0)
    assert z["guard_open"] == (z["estimate"] > 1.645 * z["se"])
    assert z["paired_open"] == (z["pilot_full"] > 0)
    assert np.isclose(
        z["stale"] * 10368, z["old_gate"] * (z["pilot_full"] + z["test_full"])
    )
    for m, g in [
        ("greedy", "open"),
        ("guard", "guard_open"),
        ("paired", "paired_open"),
    ]:
        assert np.isclose(z[m] * 10368, z["pilot_net"] + z[g] * z["test_full"])
    b[i, s, r] = z
assert len(b) == 3200
for row in read("tests"):
    d = []
    for i in range(160):
        a = [v for (block, s, r), v in b.items() if block == i]
        assert len(a) == 20
        d.append(np.mean([z["greedy"] - z[row["reference"]] for z in a]))
    l, h = t.interval(
        1 - 0.05 / 4, 159, loc=np.mean(d), scale=np.std(d, ddof=1) / np.sqrt(160)
    )
    assert np.allclose(
        [np.mean(d), l, h], [float(row[k]) for k in ("diff", "lower", "upper")]
    )
for row in read("summary"):
    a = [
        v
        for (_, _, r), v in b.items()
        if row["target"] == "all" or r == float(row["target"])
    ]
    for k in row.keys() - {"target", "greedy_deployment"}:
        assert np.isclose(np.mean([v[k] for v in a]), float(row[k]))
    assert np.isclose(
        np.mean([v["test_full"] * v["open"] / 9216 for v in a]),
        float(row["greedy_deployment"]),
    )
print("PASS 3200 records, charges, choices, summaries and simultaneous intervals")
