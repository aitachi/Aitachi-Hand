"""Independent check of locked contrasts from paired summaries, not test episodes."""

import numpy as np, csv, json
from pathlib import Path
from scipy.stats import t

with open("pairs.csv") as f:
    rows = list(csv.DictReader(f))
a = {(r["arm"], int(r["draw"])): float(r["net"]) for r in rows}


def u(k):
    return np.array([a[k, i] for i in range(20)])


raw = json.loads(Path("r01/sac.json").read_text())
g = []
for i in range(20):

    def val(k, j):
        def score(d):
            return d[0] + 0.1 * d[1]

        return raw[k]["delay"][
            max([j, j + 20], key=lambda q: score(raw[k]["valid"][q]))
        ][0]

    g.append(val("eval", 120 + i) - val("ref", i))
expected = [
    u("actor") - u("plain"),
    u("both") - u("prior"),
    u("both") - u("actor"),
    u("both") - u("rule"),
    u("both") + u("plain") - u("actor") - u("prior"),
    np.array(g),
]
with open("tests.csv") as f:
    for r, b in zip(csv.DictReader(f), expected, strict=True):
        lo, hi = t.interval(
            1 - 0.05 / 6, 19, loc=b.mean(), scale=b.std(ddof=1) / np.sqrt(20)
        )
        np.testing.assert_allclose(
            [float(r[k]) for k in ["net", "lower", "upper"]], [b.mean(), lo, hi]
        )
        assert int(r["wins"]) == sum(b > 0)
print("PASS six corrected comparisons and signs")
