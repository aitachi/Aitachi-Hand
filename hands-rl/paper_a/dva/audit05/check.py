"""Verify pilot scoring and reconstruct tests by named fields."""

from pathlib import Path
import csv
from scipy.stats import t
import numpy as np

root = Path(__file__).resolve().parent


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


b = {}
for r in read("blocks"):
    a = {k: float(v) for k, v in r.items()}
    key = a["block"], a["reliability"]
    assert key not in b and a["paid"] == a["high"] // 2
    b[key] = a
    for rule in ["raw", "guard", "adjusted"]:
        if rule == "guard":
            assert a["guard_gate"] == (a["raw"] > 1.645 * a["se"])
        else:
            assert a[rule + "_gate"] == (a[rule] > 0)
            assert np.isclose(a[rule + "_mse"], (a[rule] - a["truth"]) ** 2)
        assert np.isclose(
            10368 * a[rule + "_net"],
            a["pilot_net"] + a[rule + "_gate"] * a["deployment_total"],
        )
    assert np.isclose(
        10368 * (a["adjusted_net"] - a["raw_net"]),
        (a["adjusted_gate"] - a["raw_gate"]) * a["deployment_total"],
    )
assert len(b) == 800
for row in read("summary"):
    sel = [
        v
        for (_, j), v in b.items()
        if row["reliability"] == "all" or j == float(row["reliability"])
    ]
    for k in row.keys() - {"reliability"}:
        assert np.isclose(np.mean([v[k] for v in sel]), float(row[k]))
for row, (x, y) in zip(
    read("tests"),
    [
        ("raw_mse", "adjusted_mse"),
        ("adjusted_net", "raw_net"),
        ("adjusted_net", "guard_net"),
        ("adjusted_net", None),
    ],
    strict=True,
):
    d = np.array(
        [
            np.mean([b[i, j / 4][x] - b[i, j / 4].get(y, 0) for j in range(5)])
            for i in range(160)
        ]
    )
    lo, hi = t.interval(
        1 - 0.05 / 4, 159, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(160)
    )
    assert np.allclose(
        [d.mean(), lo, hi], [float(row[k]) for k in ("mean", "lower", "upper")]
    )
z = [v for v in b.values() if v["raw_gate"] != v["adjusted_gate"]]
print(
    "PASS 800 records. Changed, improved, reduced",
    len(z),
    sum(v["adjusted_net"] > v["raw_net"] for v in z),
    sum(v["adjusted_net"] < v["raw_net"] for v in z),
)
print(
    "MSE reduction %",
    100
    * (
        1
        - sum(v["adjusted_mse"] for v in b.values())
        / sum(v["raw_mse"] for v in b.values())
    ),
)
