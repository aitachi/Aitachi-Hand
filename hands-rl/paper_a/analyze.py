"""Reproduce the frozen analysis from the paired, label-level archive."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

D = Path(__file__).resolve().parent
TASKS = ["nav", "hopper", "grasp", "graspseq", "walker"]
ALGS = ["ppo", "sac", "td3", "trpo", "a2c"]
ARMS = [
    "prior",
    "reject",
    "noisy",
    "exact",
    "delay",
    "drop",
    "drift",
    "joint",
    "early",
    "late",
    "stored",
    "proxy",
    "native",
]
CAL = [3001, 3002, 3003]
TEST = list(range(3101, 3111))
SD = 0.002


def write(name, rows):
    with (D / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pack():
    Z = []
    Y = []
    L = []
    meta = []
    for t in TASKS:
        for m, s in [("ppo", s) for s in CAL] + [(m, s) for m in ALGS for s in TEST]:
            with np.load(D / "out" / f"{t}_{m}_{s}.npz", allow_pickle=False) as w:
                assert w["arms"].tolist() == ARMS
                steps, version, device, sha = w["meta"]
                meta.append(
                    {
                        "task": t,
                        "method": m,
                        "seed": s,
                        "steps": int(steps),
                        "torch": version,
                        "device": device,
                        "sha256": sha,
                    }
                )
                Z.append(w["z"])
                Y.append(w["y"])
                L.append(w["length"])
    write("manifest", meta)
    np.savez_compressed(D / "paired.npz", z=Z, y=Y, length=L)


def load():
    with np.load(D / "paired.npz", allow_pickle=False) as w:
        y = w["y"].astype(float).reshape(5, 53, 13, 128)
        z = w["z"].reshape(5, 53, 128)
        l = w["length"].reshape(y.shape)
    assert np.all(np.isin(y, [0, 1])) and np.isfinite(z).all() and (l > 0).all()
    for q in y, l:
        assert np.array_equal(q[:, :, 3], q[:, :, 12]) and np.array_equal(
            q[:, :, 9], q[:, :, 10]
        )
    assert np.all(z[:, 3:] == np.tile(z[:, 3:13], (1, 5, 1)))
    return z, y


def fit(z, y, target, arm):
    # Per target, strictly exclude that environment, every evaluation actor
    # and both large-magnitude strata. No target outcomes enter the selector.
    keep = np.arange(5) != target
    b = bins(z[keep, :3, :64]).ravel()
    a = y[keep, :3, :, :64][:, :, [0, 1, arm]].transpose(0, 1, 3, 2).reshape(-1, 3)
    assert a.shape == (768, 3)
    return np.stack([a[b == i].mean(0) for i in range(4)]), a.mean(0), np.bincount(b)


def bins(z):
    return np.searchsorted([-0.10, 0.0, 0.10], z, side="right")


def choose(q, z, price, allowed=(0, 1, 2)):
    scores = q[bins(z)] - [0.0, 0.0, price]
    scores[..., list(set(range(3)) - set(allowed))] = -np.inf
    return scores.argmax(-1)


def compare(a, b, margin=0.02):
    d = (a - b).mean((0, 2))
    assert d.shape == (10,)
    mean = d.mean()
    se = d.std(ddof=1) / np.sqrt(10)

    def p(x):
        if se == 0:
            return float(x <= 0)
        return float(student.sf(x / se, 9))

    return {
        "delta": mean,
        "se": se,
        "lo90": mean - student.ppf(0.95, 9) * se,
        "hi90": mean + student.ppf(0.95, 9) * se,
        "p_greater": p(mean),
        "tost_lower": p(mean + margin),
        "tost_upper": p(margin - mean),
        "p_equivalence": max(p(mean + margin), p(margin - mean)),
        "seed_deltas": d.tolist(),
    }


def hierarchical(d):
    # Frozen calibration, fixed task and stratum weights. Paired episode contrasts.
    rng = np.random.default_rng(145)
    v = d.reshape(5, 10, 4, 32).transpose(1, 0, 2, 3)
    boot = []
    for _ in range(100):
        seed = rng.integers(0, 10, (100, 10))
        idx = rng.integers(0, 32, (100, 10, 5, 4, 32))
        boot.extend(np.take_along_axis(v[seed], idx, -1).mean((1, 2, 3, 4)))
    return np.quantile(boot, [0.025, 0.975]).tolist()


def evaluate(z, y, alg, arm, price):
    # Arrays are task x paired seed x episode x action.
    a = slice(3 + 10 * alg, 13 + 10 * alg)
    X = z[:, a]
    U = y[:, a][:, :, [0, 1, arm]].transpose(0, 1, 3, 2)
    tables = [fit(z, y, t, arm) for t in range(5)]

    def pick(allowed):
        return np.stack([choose(tables[t][0], X[t], price, allowed) for t in range(5)])

    def reward(k):
        return np.take_along_axis(U, k[..., None], -1)[..., 0]

    k = pick((0, 1, 2))
    no = pick((0, 1))

    def value(m):
        return reward(m) - price * (m == 2) - SD

    u = reward(k)
    net = value(k)
    # Uniform within each task x training seed at the gate's query count.
    prob = (k == 2).mean(2, keepdims=True)
    random = (1 - prob) * reward(no) + prob * (U[..., 2] - price) - SD
    v = {
        "prior": U[..., 0],
        "reject": U[..., 1],
        "measure": U[..., 2] - price,
        "gate": net,
        "matched": random,
        "free_choice": value(no),
        "no_reject": value(pick((0, 2))),
        "pilot_direct": y[:, a, 11] - SD,
        "sign": reward((X < 0).astype(int)) - SD,
        "global_fixed": np.stack(
            [
                (U[t] - [0, 0, price])[..., np.argmax(table[1] - [0, 0, price])]
                for t, table in enumerate(tables)
            ]
        ),
    }
    return v, k, u


def main():
    z, y = load()
    metrics = []
    checks = {}
    routes = []
    slices = []
    for arm in [2, 3, 4, 5, 6, 7]:
        for price in [0.0, 0.005, 0.01, 0.02, 0.05]:
            for alg, name in enumerate(ALGS):
                v, k, u = evaluate(z, y, alg, arm, price)
                metrics.append(
                    dict(
                        algorithm=name,
                        sensor=ARMS[arm],
                        price=price,
                        keep=(k == 0).mean(),
                        reject_rate=(k == 1).mean(),
                        buy=(k == 2).mean(),
                        success=u.mean(),
                        **{key: x.mean() for key, x in v.items()},
                    )
                )
                if arm != 2 or price != 0.01:
                    continue
                for t, task in enumerate(TASKS):
                    for j, label in enumerate(
                        ["small+", "small-", "large+", "large-", "all"]
                    ):
                        idx = (
                            t,
                            slice(None),
                            slice(j * 32, (j + 1) * 32) if j < 4 else slice(None),
                        )
                        slices.append(
                            dict(
                                method=name,
                                task=task,
                                stratum=label,
                                buy=(k[idx] == 2).mean(),
                                **{key: x[idx].mean() for key, x in v.items()},
                            )
                        )
                if alg:
                    continue
                for t, task in enumerate(TASKS):
                    q, _, n = fit(z, y, t, arm)
                    for i, row in enumerate(q):
                        routes.append(
                            {
                                "task": task,
                                "bin": i,
                                "n": n[i],
                                "prior": row[0],
                                "reject": row[1],
                                "measure": row[2],
                                "chosen": ARMS[int(np.argmax(row - [0, 0, price]))],
                            }
                        )
                for key in v:
                    if key != "gate":
                        checks[key] = compare(v["gate"], v[key])
                        if key in ("prior", "reject", "measure", "matched"):
                            checks[key]["bootstrap95"] = hierarchical(
                                v["gate"] - v[key]
                            )
                checks["prior_vs_exact"] = compare(v["prior"], y[:, 3:13, 3])
                checks["early_vs_late"] = compare(y[:, 3:13, 8], y[:, 3:13, 9])
                checks["primary_p"] = max(
                    checks[key]["p_greater"] for key in ["prior", "reject", "measure"]
                )
    write("results", metrics)
    write("routes", routes)
    write("slices", slices)
    (D / "tests.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if (D / "out").exists():
        pack()
    main()
