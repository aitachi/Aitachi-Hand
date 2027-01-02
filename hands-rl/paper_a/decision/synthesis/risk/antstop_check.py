"""Read-only A171.3 evidence audit. Requires NumPy, no simulator or training imports.

From risk run python -B antstop_check.py after all files are available.
--source-only checks just the initial banks before evaluation.
The archived physical ledgers do not contain the per-branch state histories or
the teacher draws. We verify recorded pre_error, every available utility prefix,
recomputed initial positions and the free action paths, not hidden simulator state.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import csv
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

BASE = Path("antstop")
TASKS = ("ppo", "sac", "td3")
PATHS = (Path("../../../dva/runs"), Path("../../../regret/weights"))
SIZES = {1: 80, 2: 40, 3: 60, 4: 200, 5: 200}
METHODS = ("local", "source", "grid", "never", "sparse", "oldtail", "shuffle")
CONDITIONS = (
    (0.055, "primary"),
    (0.005, "frozen"),
    (0.005, "reselect"),
    (0.165, "frozen"),
    (0.165, "reselect"),
)
REFERENCES = ("source", "grid", "never")
STEPS = 16
MAXERR = 1e-5


def close(a, b, label, atol=1e-8):
    np.testing.assert_allclose(
        a, b, atol=atol, rtol=0, equal_nan=False, err_msg=str(label)
    )


def digest(p):
    if p.suffix in (".md", ".py"):
        x = p.read_text(encoding="utf8").encode()
    else:
        x = p.read_bytes()
    return hashlib.sha256(x).hexdigest()


def motor_path(root, alg, s):
    return root / f"ant_{alg}_{38100 + s}_weights.npz"


def bank(lag, b, k, i):
    return BASE / f"bank{lag}{b}{k}{i}.npz"


def ledger_keys(which):
    for lag, b in itertools.product(range(2), which):
        for k, i in itertools.product([1, 2] if b < 3 else [0], range(3)):
            yield lag, b, k, i


def locks():
    data = json.loads((BASE / "lock.json").read_text())
    paths = {
        Path(p)
        for p in (
            "antstop.md",
            "antstop.py",
            "world.py",
            "hopper.py",
            "walker/review.md",
            "walker_fit.py",
            "deadline.py",
        )
    }
    paths.update(
        motor_path(r, a, s) for r, a, s in itertools.product(PATHS, TASKS, range(3))
    )
    assert len(data) == len(set(data.values())) == len(paths) == 25
    assert data == {p.as_posix(): digest(p) for p in paths}, "initial lock mismatch"


def bank_seed(lag, b, k, i):
    return 352410000 + lag * 1000000 + b * 100000 + k * 10000 + i * 100


def seed_audit():
    seeds = [bank_seed(0, 0, 0, i) + j for i in range(3) for j in (0, 1, 2)]
    seeds.extend(bank_seed(*args) + j for args in ledger_keys(SIZES) for j in (0, 1))
    seeds.extend(352990000 + 100 * l + m for l in range(2) for m in range(9))
    seeds.extend(353990000 + c for c in range(4))
    assert len(set(seeds)) == len(seeds), "seed reuse"
    return len(seeds)


@lru_cache(None)
def motor(group, i, idx):
    alg = TASKS[i]
    layers = (
        ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"),
        ("latent_pi.0", "latent_pi.2", "mu"),
        ("mu.0", "mu.2", "mu.4"),
    )[i]
    with np.load(motor_path(PATHS[group], alg, idx), allow_pickle=False) as archive:
        mean = archive["mean"].astype("f")
        sd = np.sqrt(archive["var"].astype("f") + 1e-8)
        nets = [
            (archive[x + ".weight"].astype("f").T, archive[x + ".bias"].astype("f"))
            for x in layers
        ]
    return mean, sd, nets


def actions(q, a, observer, group, i, idx):
    # Teacher velocity and privileged contact channels are never used here.
    prev = np.concatenate((q[:, :1], q[:, :-1]), axis=1)
    last = np.zeros_like(a)
    last[:, 1:] = a[:, :-1]
    start = np.zeros_like(q[:, :, :1])
    start[:, 0] = 1
    f = np.concatenate([q, prev, (q - prev) / 0.05, last, start], -1)
    v = np.clip(f @ observer[:-1] + observer[-1], -10, 10)
    mean, sd, nets = motor(group, i, idx)
    block = np.zeros((*q.shape[:2], len(mean)), dtype=np.float32)
    block[..., :13] = q
    block[..., 13:27] = v
    o = np.clip((block - mean) / sd, -10, 10)
    for j, (w, b) in enumerate(nets):
        o = o @ w + b
        if j < 2:
            o = np.tanh(o) if not i else np.maximum(o, 0)
    return np.tanh(o) if i else np.clip(o, -1, 1)


def audit_bank(args, observer):
    lag, b, k, i = args
    path = bank(*args)
    n = SIZES[b]
    count = STEPS + 1 - lag
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == {
            "q",
            "a",
            "utility",
            "seed",
            "source_index",
            "pre_error",
        }, path
        s = bank_seed(*args)
        assert z["seed"].shape == () and z["seed"] == s, path
        idx = (np.arange(3) + k) % 3
        np.testing.assert_array_equal(z["source_index"], idx, err_msg=str(path))
        assert (idx != np.arange(3)).all() if b < 3 else (idx == np.arange(3)).all()
        assert z["pre_error"].shape == () and 0 <= z["pre_error"] <= 1e-6, path
        q, a, y = [z[key] for key in ("q", "a", "utility")]
    assert (
        q.shape == (3, n, 16, 13)
        and a.shape == (3, n, 16, 8)
        and y.shape == (3, n, count, 16)
    )
    assert all(x.dtype == np.float32 and np.isfinite(x).all() for x in (q, a, y))
    assert np.abs(a).max() <= 1 and y.max() <= 1 and y.min() >= -1.510001
    p0 = np.random.default_rng(s).uniform(-1, 1, (3, n, 15))[:, :, 2:] * 0.1
    p0[:, :, 0] += 0.75
    p0[:, :, 1] += 1
    np.testing.assert_array_equal(q[:, :, 0], p0.astype("f"), err_msg=str(path))
    err = 0.0
    for f in range(3):
        res = actions(q[f], a[f], observer[f], int(b >= 3), i, idx[f])
        err = max(err, float(np.abs(a[f] - res).max()))
    assert err < MAXERR, (path, "free action error", err)
    # Slot j+1 orders at j. Lag one still uses refusal at j.
    for j in range(count - 1):
        np.testing.assert_array_equal(
            y[:, :, j + 1, : j + lag],
            y[:, :, 0, : j + lag],
            err_msg=f"{path} order {j}",
        )
    return err


def raw_audit(source_only):
    locks()
    planned = list(ledger_keys([1, 2, 3] if source_only else SIZES))
    assert {
        p.name for p in BASE.glob("bank*.npz") if not source_only or p.name[5] in "123"
    } == {bank(*x).name for x in planned}
    with np.load(BASE / "observer.npz", allow_pickle=False) as z:
        assert z["arr_0"].shape == (3, 49, 14) and z["arr_1"].shape == (3, 63, 14)
        assert np.isfinite(z["arr_0"]).all() and np.isfinite(z["arr_1"]).all()
        obs = z["arr_0"]
    err = max(audit_bank(args, obs) for args in planned)
    print(
        "raw banks",
        len(planned),
        "distinct seed addresses",
        seed_audit(),
        "max free-action error",
        err,
    )


def fit_lock():
    paths = [Path("antstop_fit.py"), BASE / "lock.json", BASE / "observer.npz"]
    paths.extend(bank(*x) for x in ledger_keys([1, 2, 3]))
    paths.extend(BASE / f"fit{l}{f}.npz" for l in range(2) for f in range(3))
    saved = json.loads((BASE / "fit_lock.json").read_text())
    assert len(paths) == len(saved) == 39
    assert saved == {p.as_posix(): digest(p) for p in paths}, "fit lock mismatch"


@lru_cache(None)
def ledger(lag, b, k, i):
    with np.load(bank(lag, b, k, i), allow_pickle=False) as arc:
        q = arc["q"].astype("d")
        a = arc["a"].astype("d")
        y = arc["utility"].astype("d").sum(-1)
    prev = q.copy()
    prev[:, :, 1:] = q[:, :, :-1]
    last = np.zeros_like(a)
    last[:, :, 1:] = a[:, :, :-1]
    base = np.concatenate([q, prev, (q - prev) / 0.05, last], axis=-1)
    return np.concatenate([base, np.abs(base)], axis=-1)[:, :, : STEPS - lag], y


def samples(lag, b, f):
    motors = []
    xs = []
    ys = []
    for k in (1, 2):
        for alg in range(3):
            idx = (f + k) % 3
            motors.append((alg, idx))
            x, y = ledger(lag, b, k, alg)
            xs.append(x[f])
            ys.append(y[f])
    assert set(motors) == {(i, j) for i in range(3) for j in range(3) if j != f}
    return np.stack(xs), np.stack(ys)


def regression(lag, fold):
    x, y = samples(lag, 1, fold)
    t = 16 - lag
    assert x.shape == (6, 80, t, 94)
    threshold = np.quantile(y[:, :, 0], 0.1, axis=1)[:, None, None]
    billed = y.copy()
    billed[:, :, 1:] -= 0.055
    z = 0.75 * billed - 2.5 * np.maximum(0, threshold - billed)
    gains = (z[:, :, 1:] - z[:, :, :1]).reshape(-1, t)
    n = gains.shape[0]
    x = x.reshape(n, t, 94)
    option = np.zeros(n)
    w = np.empty((t, 95))
    for j in range(t - 1, -1, -1):
        u = x[:, j]
        means = u.mean(0)
        sd = np.maximum(1e-6, u.std(0))
        design = np.column_stack(((u - means) / sd, np.ones(n)))
        # Independent augmented normal equations, leaving the intercept unpenalized.
        matrix = design.T @ design + np.diag([0.05 * n] * 94 + [0.0])
        yj = gains[:, j] - option
        coeff = np.linalg.solve(matrix, design.T @ yj)
        pred = design @ coeff
        hat = np.sum(design * np.linalg.solve(matrix, design.T).T, axis=1)
        assert np.all((hat >= 0) & (hat < 1))
        use = (pred - hat * yj) > 0
        option[use] = gains[use, j]
        w[j, :94] = coeff[:-1] / sd
        w[j, -1] = coeff[-1] - means @ w[j, :94]
    return w


def rules(x, w, levels):
    predicted = (x * w[:, :-1]).sum(-1) + w[:, -1]
    ordered = np.arange(1, len(w) + 1)
    result = np.zeros((*predicted.shape[:-1], len(levels) + 1), dtype=np.int64)
    for h, c in enumerate(levels, 1):
        hit = np.where(predicted > c, ordered, len(w) + 1).min(-1)
        result[..., h] = np.where(hit <= len(w), hit, 0)
    return result


def bottom(x):
    n = len(x) // 10
    return np.partition(x, n - 1, axis=0)[:n].mean(0)


def quality(y, idx, price, old=False):
    # Keep motors equally weighted. Sort after subtracting the online fees.
    diffs = []
    for util, which in zip(y, idx):
        chosen = util[np.arange(len(util))[:, None], which] - price * (which != 0)
        rel = chosen - util[:, 0:1]
        if old:
            low = rel[np.argsort(util[:, 0], kind="stable")[: len(util) // 10]].mean(0)
        else:
            low = bottom(chosen) - bottom(util[:, 0])
        diffs.append(np.stack([rel.mean(0), low]))
    return np.mean(diffs, axis=0).min(0)


def fit_audit():
    fit_lock()
    models = {}
    largest = 0.0
    for l, f in itertools.product(range(2), range(3)):
        with np.load(BASE / f"fit{l}{f}.npz", allow_pickle=False) as fit:
            w, h, q, sel = [fit[k] for k in ("w", "levels", "quality", "selection")]
        m = 16 - l
        assert (
            w.shape == (m, 95)
            and h.shape == (m,)
            and q.shape == (3, 3, 7, m + 1)
            and sel.shape == (3, 3, 7)
        )
        estimated = regression(l, f)
        close(estimated, w, (l, f, "coefficients"), 1e-7)
        largest = max(largest, np.max(np.abs(estimated - w)))
        x, _ = samples(l, 1, f)
        maxgain = ((x * w[:, :-1]).sum(-1) + w[:, -1]).max(-1)
        close(h, np.r_[0, np.quantile(maxgain, np.arange(1, m) / m)], (l, f, "levels"))
        assert np.isfinite(h).all()
        sx, sy = samples(l, 2, f)
        src = rules(sx, w, h)
        for i in range(3):
            x, y = ledger(l, 3, 0, i)
            x, y = x[f : f + 1], y[f : f + 1]
            opt = rules(x, w, h)
            schedule = np.broadcast_to(np.arange(m + 1), y.shape)
            perm = np.random.default_rng(352990000 + 100 * l + 3 * i + f).permutation(
                60
            )
            for ip, price in enumerate((0.055, 0.005, 0.165)):
                grid = quality(y, schedule, price)
                sparse = np.where(
                    (np.arange(m + 1) > 0) & (np.arange(m + 1) % 2 == 0), -np.inf, grid
                )
                scores = np.stack(
                    [
                        quality(y, opt, price),
                        quality(sy, src, price),
                        grid,
                        np.zeros_like(grid),
                        sparse,
                        quality(y, opt, price, True),
                        quality(y[:, perm], opt, price),
                    ]
                )
                close(scores, q[i, ip], (l, f, i, price, "calibration"))
                np.testing.assert_array_equal(sel[i, ip], q[i, ip].argmax(-1))
                # Numerical differences at ties must not affect utility selection.
                close(
                    scores[np.arange(7), sel[i, ip]],
                    scores.max(-1),
                    (l, f, i, price, "chosen"),
                    1e-12,
                )
            models[l, 3 * i + f] = (w, h, sel[i])
    print(
        "Verified 39-file fit lock, 6 regressions and 378 calibration decisions, max coefficient difference",
        largest,
    )
    return models


FIELDS = (
    "mean",
    "tail",
    "order_rate",
    "physical",
    "fee",
    "calibration",
    "online_mean",
    "online_tail",
)


def read_table(name, fields):
    out = {}
    with (BASE / f"{name}.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            key = tuple(
                float(row[k]) if k in ("lag", "sigma", "price", "seed") else row[k]
                for k in fields
            )
            assert key not in out, (name, "duplicate", key)
            out[key] = row
    return out


def compare(table, key, expect, fields=FIELDS):
    observed = table.pop(key)
    close([float(observed[f]) for f in fields], expect, key, 1e-10)
    return observed


def resample(billed, c):
    # Replicate the paired motor-conditional bootstrap, using independently
    # sorted order statistics rather than the production partition routine.
    rng = np.random.default_rng(353990000 + c)
    draws = np.zeros((20000, 3, 2))
    for motor in billed:
        for j in range(0, 20000, 250):
            ix = rng.integers(200, size=(250, 200))
            r = motor.T[ix]
            e = np.stack([r.mean(1), np.sort(r, axis=1)[:, :20].mean(1)], axis=2)
            draws[j : j + 250] += (e[:, :1] - e[:, 1:]) / len(billed)
    return np.quantile(draws, [0.025 / 24, 1 - 0.025 / 24], axis=0)


def test_audit(models, bootstrap):
    prefix = ("lag", "sigma", "price", "mode", "algorithm", "method")
    cells = read_table("cells", prefix)
    motors = read_table("motors", prefix + ("seed",))
    tests = read_table("tests", ("lag", "sigma", "reference", "endpoint"))
    volume = read_table("volume", ("lag", "sigma", "reference"))
    assert (len(cells), len(motors), len(tests), len(volume)) == (560, 1260, 24, 12)
    for c in range(4):
        lag, noise = divmod(c, 2)
        shock = 0.4 * noise
        with np.load(BASE / f"choices{c}.npz", allow_pickle=False) as z:
            actions = z["index"]
        assert actions.shape == (9, 5, 7, 200) and actions.dtype.kind in "iu"
        assert (
            actions.min() >= 0
            and actions.max() <= 16 - lag
            and not actions[:, :, 3].any()
        )
        for p in (1, 3):
            np.testing.assert_array_equal(actions[:, p], actions[:, 0])
        for p, (price, mode) in enumerate(CONDITIONS):
            phys = np.empty((9, 7, 200))
            dose = actions[:, p]
            for i, f in itertools.product(range(3), repeat=2):
                a = i * 3 + f
                x, y = ledger(lag, 4 + noise, 0, i)
                w, h, sel = models[lag, a]
                which = sel[[0, 0, 1, 0, 2][p]]
                opts = rules(x[f], w, h)
                for j, method in enumerate(METHODS):
                    k = which[j]
                    expected = (
                        np.full(200, k)
                        if method in ("grid", "sparse", "never")
                        else opts[:, k]
                    )
                    np.testing.assert_array_equal(
                        dose[a, j], expected, err_msg=str((c, p, a, method))
                    )
                    phys[a, j] = y[f, np.arange(200), expected]
            fee = price * (dose > 0)
            cost = np.array(
                [
                    price * 60 * (16 - lag) if key not in ("source", "never") else 0.0
                    for key in METHODS
                ]
            )
            online = phys - fee
            billed = online - cost[None, :, None] / 200

            def summary(x):
                return np.stack(
                    [x.mean(-1), np.sort(x, axis=-1)[..., :20].mean(-1)], -1
                )

            endpoints = summary(billed)
            before = summary(online)
            close(
                endpoints,
                before - cost[None, :, None] / 200,
                "constant local charge",
                1e-12,
            )
            for j, method in enumerate(METHODS):
                block = np.column_stack(
                    (
                        endpoints[:, j],
                        (dose[:, j] != 0).mean(-1),
                        phys[:, j].mean(-1),
                        fee[:, j].mean(-1),
                        np.full(9, cost[j] / 200),
                        before[:, j],
                    )
                )
                for a, values in enumerate(block):
                    key = (
                        lag,
                        shock,
                        price,
                        mode,
                        TASKS[a // 3],
                        method,
                        38100 + a % 3,
                    )
                    compare(motors, key, values)
                for i, alg in enumerate((*TASKS, "all")):
                    values = (block if i == 3 else block[i * 3 : i * 3 + 3]).mean(0)
                    compare(cells, (lag, shock, price, mode, alg, method), values)
            if p:
                continue
            if bootstrap:
                bounds = resample(billed[:, :4], c)
            for j, ref in enumerate(REFERENCES, 1):
                # Exact equality counts depend on the order of a floating sum.
                # Match its order for this count only. Point estimates use sort.
                parts = np.partition(billed, 19, axis=-1)[..., :20].mean(-1)
                native = np.stack([billed.mean(-1), parts], -1)
                close(native, endpoints, "tail sorting", 1e-12)
                gap = (endpoints[:, 0] - endpoints[:, j]).mean(0)
                raw = (before[:, 0] - before[:, j]).mean(0)
                bills = cost[0] - cost[j]
                entry = compare(
                    volume,
                    (lag, shock, ref),
                    [bills, *gap, *(raw - bills / 2000), *raw],
                    [
                        "bills",
                        "mean_200",
                        "tail_200",
                        "mean_2000",
                        "tail_2000",
                        "mean_inf",
                        "tail_inf",
                    ],
                )
                v = entry["minimum_integer_volume_for_both"]
                if raw.min() > 0:
                    v = int(v)
                    assert (
                        v >= 1
                        and raw.min() * v >= bills - 1e-10
                        and raw.min() * (v - 1) <= bills + 1e-10
                    )
                else:
                    assert v == "none"
                for h, name in enumerate(("mean", "tail")):
                    delta = native[:, 0, h] - native[:, j, h]
                    row = compare(
                        tests,
                        (lag, shock, ref, name),
                        [gap[h], (delta > 0).sum(), (delta == 0).sum()],
                        ["difference", "positive_motors", "tied_motors"],
                    )
                    observed = [float(row["lower"]), float(row["upper"])]
                    assert np.isfinite(observed).all() and observed[0] <= observed[1]
                    if bootstrap:
                        close(
                            observed,
                            bounds[:, j - 1, h],
                            (lag, shock, ref, name),
                            1e-10,
                        )
        print("verified cell", c, "bootstrap", bootstrap, flush=True)
    assert not (cells or motors or tests or volume)
    print(
        "PASS 252000 held-out decisions, 1260 motor rows, 560 cells, 12 volume and 24 endpoint contrasts"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O so checks cannot be skipped")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-only", action="store_true")
    ap.add_argument(
        "--bootstrap",
        action="store_true",
        help="also replay 20,000 paired resamples per cell",
    )
    args = ap.parse_args()
    raw_audit(args.source_only)
    models = fit_audit()
    if not args.source_only:
        test_audit(models, args.bootstrap)
