"""Independent table reconstructions and checks for accounting and seed counts."""

import csv, numpy as np
from pathlib import Path
from scipy.stats import t

root = Path(__file__).parent


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def check(d, row, count, key="diff"):
    assert len(d) == 128
    lo, hi = t.interval(
        1 - 0.05 / count, 127, loc=np.mean(d), scale=np.std(d, ddof=1) / np.sqrt(128)
    )
    assert np.allclose(
        [np.mean(d), lo, hi],
        [float(row[k]) for k in (key, "low", "high")],
        atol=1e-11,
        rtol=1e-9,
    )


def blocks(name, keys):
    rows = read(name)
    b = {tuple(r[k] for k in keys.split()): r for r in rows}
    assert len(b) == len(rows)
    return b


b = blocks("blocks", "task seed delay")
tasks = list(dict.fromkeys(r[0] for r in b))
for r in read("primary"):
    ts = tasks[:9] if r["set"] == "familiar" else tasks[9:]
    left, right = [
        ("menu_veto", "menu_mse"),
        ("menu_veto", "full_mse"),
        ("full_veto", "full_mse"),
    ][int(r["contrast"])]
    vals = []
    for j in range(128):
        rows = [b[k, str(73000000 + tasks.index(k) * 1000 + j), "0"] for k in ts]
        vals.append(
            np.mean([float(v["net_" + left]) - float(v["net_" + right]) for v in rows])
        )
    check(vals, r, 6)
for j in range(128):
    a, c = [b["sense", str(73002000 + j), str(i)] for i in [0, 1]]
    for col in ["net_never", "tail_never", "orders_never", "pick_mse", "pick_veto"]:
        assert a[col] == c[col]
l = blocks("lag_blocks", "clipped lag seed rule")
assert len(l) == 6144
for r in read("lag_tests"):
    check(
        [
            float(l["True", r["lag"], str(76100000 + i), "forecast"]["net"])
            - float(l["True", r["lag"], str(76100000 + i), r["ref"]]["net"])
            for i in range(128)
        ],
        r,
        9,
    )
s = blocks("stress_blocks", "scale delay block rule")
assert len(s) == 5760
for r in read("stress"):
    if float(r["scale"]) == 1:
        continue
    check(
        [
            float(s[r["scale"], r["delay"], str(i), "calibrated"]["net"])
            - float(s[r["scale"], r["delay"], str(i), "stale"]["net"])
            for i in range(128)
        ],
        r,
        6,
        "change",
    )
g = blocks("gate_blocks", "scale delay block rule")
assert len(g) == 7680
dif = []
for r in read("gate"):

    def diff(ref):
        vals = []
        for i in range(128):
            x = []
            for d in "136":
                row = lambda k: g[r["scale"], d, str(i), k]
                assert (
                    row("gate")["net"]
                    == row("raw" if row("gate")["active"] == "1" else "stale")["net"]
                )
                x.append(float(row("gate")["net"]) - float(row(ref)["net"]))
            vals.append(np.mean(x))
        return vals

    check(diff(r["reference"]), r, 5)
    dif.append(diff("raw"))
x = np.array(dif)
same = x[2]
shift = x[[0, 1, 3, 4]].mean(0)
rng = np.random.default_rng(161)
ix = rng.integers(128, size=(10000, 128))


def cut(idx):
    m = same[idx].mean(-1)
    n = shift[idx].mean(-1)
    return -n / (m - n)


print(
    "PASS 26 planned intervals, gate actions, skip invariance. Nominal mixture crossover and descriptive bootstrap interval",
    cut(np.arange(128)),
    np.quantile(cut(ix), [0.025, 0.975]),
)
