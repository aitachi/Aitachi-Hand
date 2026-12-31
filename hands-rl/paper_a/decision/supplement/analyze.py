from pathlib import Path
import csv, numpy as np
from scipy.stats import t

out = Path(__file__).resolve().parent


def save(name, header, data):
    with (out / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(data)


rows = list(csv.DictReader((out / "blocks.csv").open()))
tasks = list(dict.fromkeys(r["task"] for r in rows))
assert len(rows) == 1536 and len(tasks) == 11
opts = ["small", "medium", "rich", "mse", "veto"]
for r in rows:
    for key in ["mse", "veto"]:
        j = int(float(r["pick_" + key]))
        assert j == max(
            [0, 1, 2, opts.index(key)], key=lambda i: float(r["val_" + opts[i]])
        )
        for col in ["net_", "tail_", "orders_"]:
            assert r[col + opts[j]] == r[col + "menu_" + key]
    if r["task"] == "sense":
        assert float(r["orders_always"]) == 12 and float(r["orders_never"]) == 0
    assert all(np.isfinite(float(v)) for k, v in r.items() if k != "task" and v != "")


def select(task, lag=0):
    block = [r for r in rows if r["task"] == task and int(r["delay"]) == lag]
    assert [int(r["seed"]) for r in block] == list(
        range(
            73000000 + 1000 * tasks.index(task),
            73000000 + 1000 * tasks.index(task) + 128,
        )
    )
    return {
        k: np.array([float(r[k]) for r in block])
        for k in block[0]
        if k != "task" and block[0][k] != ""
    }


pairs = [
    ("menu_veto", "menu_mse"),
    ("menu_veto", "full_mse"),
    ("full_veto", "full_mse"),
]


def diff(a, col):
    return np.stack([a[col + i] - a[col + j] for i, j in pairs])


def interval(d, alpha):
    h = t.ppf(1 - alpha / 2, 127) * d.std(ddof=1) / np.sqrt(128)
    return d.mean(), d.mean() - h, d.mean() + h


z = np.stack([diff(select(k), "net_") for k in tasks])
tail = np.stack([diff(select(k), "tail_") for k in tasks])
rng = np.random.default_rng(161)
boot = rng.integers(128, size=(10000, 128))
tests = []
for name, sl in [("familiar", slice(9)), ("new", slice(9, None))]:
    for j, d in enumerate(z[sl].mean(0)):
        leave = (z[sl, j].sum(0) - z[sl, j]) / (len(z[sl]) - 1)
        tests.append(
            [
                name,
                j,
                *interval(d, 0.05 / 6),
                sum(d > 0),
                sum(d == 0),
                *np.quantile(d[boot].mean(1), [0.025, 0.975]),
                tail[sl, j].mean(),
                leave.mean(1).min(),
                leave.mean(1).max(),
            ]
        )
save(
    "primary.csv",
    "set contrast diff low high wins ties boot_low boot_high tail leave_min leave_max",
    tests,
)
details = []
for i, task in enumerate(tasks):
    a = select(task)
    details.append(
        [
            task,
            *z[i].mean(1),
            a["flip_menu"].mean(),
            a["flip_direct"].mean(),
            np.mean(a["pick_veto"] == 4),
            np.mean(a["pick_mse"] == 3),
            np.mean(a["net_menu_veto"] == a["net_menu_mse"]),
            a["net_menu_veto"].mean(),
            a["net_full_mse"].mean(),
        ]
    )
save(
    "tasks.csv",
    "task menu budget direct flip_menu flip_direct picks_veto picks_mse menu_tie selected_value full_mse",
    details,
)
a, b = select("sense"), select("sense", 1)
delay = []
for k in [
    "never",
    "always",
    "threshold",
    "menu_mse",
    "menu_veto",
    "full_mse",
    "full_veto",
]:
    d = b["net_" + k] - a["net_" + k]
    delay.append(
        [
            k,
            a["net_" + k].mean(),
            b["net_" + k].mean(),
            *interval(d, 0.05),
            a["orders_" + k].mean(),
            b["orders_" + k].mean(),
            (b["net_" + k] - b["net_threshold"]).mean(),
        ]
    )
save(
    "delay.csv",
    "name immediate delayed effect low high buys_now buys_lag lag_vs_threshold",
    delay,
)
for r in tests:
    print(r[0], r[1], np.round(r[2:], 7))
for r in details:
    print(r[0], np.round(r[1:8], 6))
for r in delay:
    print(r[0], np.round(r[1:], 5))
