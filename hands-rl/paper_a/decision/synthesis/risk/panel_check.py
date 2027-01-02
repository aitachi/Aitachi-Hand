"""A171.4 independent read-only checker. NumPy and standard library only.

Run from risk with python -B panel_check.py --bootstrap. The ledgers contain
all utility prefixes, refusal-path observations/actions and maximum pre-error,
not all latent trajectories. Velocity spoofing requires a separate simulator run.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path("panel")
READ = Path("antstop")
MOTORS = tuple(Path("antfresh") / f"motor{48210 + j}.npz" for j in range(3))
PRICES = (0.055, 0.005, 0.165)
TIMES = np.array([1, 5, 9, 13])
SEEDS = (48210, 48211, 48212)
SIZE = {1: 240, 2: 480, 3: 200, 4: 200}


def eq(x, y, k, eps=1e-10):
    np.testing.assert_allclose(x, y, rtol=0, atol=eps, err_msg=str(k), equal_nan=False)


def checksum(p):
    raw = (
        p.read_text(encoding="utf-8").encode()
        if p.suffix in (".md", ".py")
        else p.read_bytes()
    )
    return hashlib.sha256(raw).hexdigest()


def free_actions(x, u, fold, obs):
    # No privileged velocity channels in this calculation.
    prior = np.zeros_like(u)
    prior[:, 1:] = u[:, :-1]
    prev = x.copy()
    prev[:, 1:] = x[:, :-1]
    start = np.zeros_like(x[:, :, :1])
    start[:, 0] = 1.0
    z = np.concatenate((x, prev, (x - prev) / 0.05, prior, start), axis=-1)
    velocity = (z @ obs[fold, :-1] + obs[fold, -1]).clip(-10, 10)
    with np.load(MOTORS[fold], allow_pickle=False) as d:
        assert d["seed"] == SEEDS[fold] and d["steps"] == 600064
        s = np.zeros((*x.shape[:2], 105), dtype=np.float32)
        s[:, :, :13] = x
        s[:, :, 13:27] = velocity
        y = ((s - d["mean"].astype("f")) / np.sqrt(d["var"] + 1e-8).astype("f")).clip(
            -10, 10
        )
        for l in (
            "mlp_extractor.policy_net.0",
            "mlp_extractor.policy_net.2",
            "action_net",
        ):
            y = y @ d[l + ".weight"].T + d[l + ".bias"]
            y = np.tanh(y) if l != "action_net" else np.clip(y, -1, 1)
    return y


def verify_ledger(lag, b, obs):
    n = SIZE[b]
    m = 16 - lag
    seed = 364510000 + 1000000 * lag + 10000 * b
    expected = np.r_[0, TIMES] if b == 2 else np.arange(m + 1)
    file = ROOT / f"bank{lag}{b}.npz"
    with np.load(file, allow_pickle=False) as z:
        assert z["seed"].shape == () and z["seed"] == seed, file
        assert z["pre_error"].shape == () and 0 <= z["pre_error"] <= 1e-6, file
        arms, q, a, y = (z[p] for p in ("arm", "q", "a", "utility"))
    np.testing.assert_array_equal(arms, expected, err_msg=str(file))
    assert arms.dtype.kind in "ui"
    assert (
        q.shape == (3, n, 16, 13)
        and a.shape == (3, n, 16, 8)
        and y.shape == (3, n, len(arms), 16)
    )
    assert all(arr.dtype == np.float32 and np.isfinite(arr).all() for arr in (q, a, y))
    assert np.abs(a).max() <= 1 and y.min() >= -1.510001 and y.max() <= 1
    q0 = np.random.default_rng(seed).uniform(-1, 1, (3, n, 15))[:, :, 2:] * 0.1
    q0[:, :, :2] += [0.75, 1]
    np.testing.assert_array_equal(q[:, :, 0], q0.astype("f"), err_msg=str(file))
    for k, arm in enumerate(expected[1:], start=1):
        end = arm - 1 + lag
        np.testing.assert_array_equal(
            y[:, :, k, :end], y[:, :, 0, :end], err_msg=f"{file}, order {arm}"
        )
    result = []
    errors = []
    for f in range(3):
        error = float(abs(a[f] - free_actions(q[f], a[f], f, obs)).max())
        errors.append(error)
        assert error < 1e-5, (file, f, error)
        x = q[f].astype(float)
        past = x.copy()
        past[:, 1:] = x[:, :-1]
        previous = np.zeros_like(a[f], dtype=float)
        previous[:, 1:] = a[f, :, :-1]
        z = np.concatenate([x, past, (x - past) / 0.05, previous], -1)
        xs = np.concatenate((z, np.abs(z)), axis=-1)[:, :m]
        with np.load(READ / f"fit{lag}{f}.npz", allow_pickle=False) as fit:
            w = fit["w"]
            h = fit["levels"][np.arange(4) * m // 4]
        signal = (xs * w[:, :-1]).sum(-1) + w[:, -1]
        # Unavailable branches stay NaN. Index directly by actual order time+1.
        ledger = np.full((n, m + 1), np.nan)
        ledger[:, expected] = np.sum(y[f], axis=-1, dtype=float)
        result.append((ledger, signal, h))
    print(file, "max action error", max(errors), flush=True)
    return result


def tail(x):
    # Each row has equal probability. Exactly one tenth of the mass.
    n = x.shape[-1]
    q, r = divmod(n, 10)
    ordered = np.sort(x, axis=-1)
    return (10 * ordered[..., :q].sum(-1) + r * ordered[..., q]) / n


def endpoints(x):
    # x ends in [24 calibration panels, 200 new starts].
    assert x.shape[-2:] == (24, 200)
    average_tail = tail(x).mean(-1)
    mixture = tail(x.reshape(*x.shape[:-2], 4800))
    assert np.all(mixture <= average_tail + 1e-12)
    return np.stack([x.mean((-2, -1)), mixture, average_tail], axis=-1)


def sanity():
    x = np.ones((24, 200))
    x[:12] = -1.0
    eq(endpoints(x), [0, -1, 0], "mixture tail test")
    eq(tail(np.arange(15)), 1 / 3, "fractional tail")
    eq(tail(np.arange(10)), 0, "integer tail")
    x = np.broadcast_to(np.arange(200), (24, 200))
    eq(endpoints(x), [99.5, 9.5, 9.5], "refusal")
    seeds = {
        364510000 + 1000000 * l + 10000 * b + s
        for l in range(2)
        for b in SIZE
        for s in (0, 1)
    }
    assert len(seeds) == 16 and seeds.isdisjoint(range(369510000, 369510004))


NAMES = ("confirm", "flat", "grid", "never", "dynamic", "pilot", "dense")
CONDITIONS = (
    (0.055, "primary", 0),
    (0.005, "frozen", 0),
    (0.005, "reselect", 1),
    (0.165, "frozen", 0),
    (0.165, "reselect", 2),
)


def inputs():
    paths = [
        Path(s)
        for s in ("panel.md", "panel.py", "world.py", "ant_eval.py", "antstop.py")
    ]
    paths.extend(MOTORS)
    paths.append(READ / "observer.npz")
    paths.extend(READ / f"fit{l}{f}.npz" for l in range(2) for f in range(3))
    expected = {p.as_posix(): checksum(p) for p in paths}
    assert expected == json.loads((ROOT / "inputs.json").read_text())
    teacher = json.loads((READ / "fit_lock.json").read_text())
    assert all(
        k in teacher and teacher[k] == v
        for k, v in expected.items()
        if k.startswith("antstop/")
    )
    with np.load(READ / "observer.npz", allow_pickle=False) as f:
        assert f["arr_1"].shape == (3, 63, 14) and np.isfinite(f["arr_1"]).all()
        obs = f["arr_0"]
        assert obs.shape == (3, 49, 14) and np.isfinite(obs).all()
    return obs


def candidates(raw, dense=False):
    ledger, signal, h = raw
    n, m = signal.shape
    stages = np.arange(1, m + 1) if dense else TIMES
    orders = np.zeros((len(stages) + 5, n), dtype=np.int64)
    orders[1 : len(stages) + 1] = stages[:, None]
    # First strict crossing, with no label consulted before the stopping time.
    for i, t in enumerate(h):
        target = orders[len(stages) + 1 + i]
        for stage in stages:
            target[(target == 0) & (signal[:, stage - 1] > t)] = stage
    val = ledger[np.arange(n), orders]
    assert np.isfinite(val).all()
    return val, orders


def values(raw, width, dense=False):
    val, orders = candidates(raw, dense)
    return val.reshape(len(val), 24, width), orders.reshape(len(val), 24, width)


def margins(r):
    mu = r.mean(-1)
    risk = tail(r)
    return np.minimum(mu - mu[:1], risk - risk[:1])


def calibrate(raw1, raw2, cost):
    p, po = values(raw1, 10)
    v, vo = values(raw2, 20)
    d, do = values(raw1, 10, True)
    dp = d - cost * (do > 0)
    rp = p - cost * (po > 0)
    rv = v - cost * (vo > 0)
    alternatives = np.arange(9)
    winner = np.zeros((7, 24), dtype=np.int64)
    bills = np.zeros_like(winner)
    nominee = np.zeros_like(winner)
    ar = np.arange(24)
    for j, which in enumerate(NAMES):
        if which == "never":
            continue
        if which == "dense":
            bills[j] = 10 * (len(d) - 5)
            k = margins(dp).argmax(0)
        elif which == "flat":
            bills[j] = 60
            k = margins(np.concatenate((rp, rv[:, :, :5]), axis=-1)).argmax(0)
        else:
            bills[j] = 40
            subset = {"grid": np.arange(5), "dynamic": np.array([0, 5, 6, 7, 8])}.get(
                which, alternatives
            )
            k = subset[margins(rp[subset]).argmax(0)]
        nominee[j] = k
        if which in ("confirm", "grid", "dynamic"):
            # No alternative can replace a failed nominee.
            bills[j] += np.count_nonzero(vo[k, ar], axis=-1)
            chosen = rv[k, ar]
            accepted = (chosen.mean(-1) > rv[0].mean(-1)) & (tail(chosen) > tail(rv[0]))
            k = np.where(accepted, k, 0)
        winner[j] = k
    assert (bills[:6] <= 60).all() and not bills[3].any()
    return {"choice": winner, "bills": bills, "nominee": nominee}


def check_plans(lag, pilot, confirmation):
    plans = {}
    with np.load(ROOT / f"fit{lag}.npz", allow_pickle=False) as z:
        for k in ("choice", "bills", "nominee"):
            assert z[k].shape == (3, 3, 7, 24) and np.isfinite(z[k]).all()
            plans[k] = z[k]
    for f in range(3):
        for p, price in enumerate(PRICES):
            rebuilt = calibrate(pilot[f], confirmation[f], price)
            for k in rebuilt:
                np.testing.assert_array_equal(
                    plans[k][f, p], rebuilt[k], err_msg=str((lag, f, price, k))
                )
    return plans


def evaluate(raw, sel, charge, price, nominee):
    shape = (3, len(NAMES), 24, 200)
    orders = np.empty(shape, dtype=np.int64)
    returns = np.empty(shape)
    for f in range(3):
        for dense, ix in ((False, slice(None, -1)), (True, slice(-1, None))):
            val, idx = candidates(raw[f], dense)
            ids = sel[f, ix]
            orders[f, ix] = idx[ids]
            returns[f, ix] = val[ids]
    assert not orders[:, 3].any()
    assert set(np.unique(orders[:, :6])) <= {0, 1, 5, 9, 13}
    fees = price * (orders > 0)
    calibration = price * charge / 200
    net = returns - fees - calibration[..., None]
    stat = endpoints(net)
    assert np.all(net[:, 3] == net[:, 3, :1])
    eq(stat[:, 3, 1], stat[:, 3, 2], "refusal tails")
    unbilled = endpoints(returns - fees)
    all_rows = np.concatenate(
        (
            stat,
            (stat[..., 2] - stat[..., 1])[..., None],
            charge.mean(-1)[..., None],
            (orders > 0).mean((-2, -1))[..., None],
            calibration.mean(-1)[..., None],
            (nominee > 0).sum(-1)[..., None],
            (sel > 0).sum(-1)[..., None],
            returns.mean((-1, -2))[..., None],
            fees.mean((-1, -2))[..., None],
            (unbilled[..., 2] - unbilled[..., 1])[..., None],
        ),
        -1,
    )
    assert all_rows.shape == (3, 7, 12)
    return net, all_rows.mean(0)[:, :7], all_rows


def check_locks():
    paths = [
        Path("panel_fit.py"),
        ROOT / "inputs.json",
        ROOT / "fit0.npz",
        ROOT / "fit1.npz",
    ]
    paths.extend(ROOT / f"bank{lag}{b}.npz" for lag in (0, 1) for b in (1, 2))
    assert json.loads((ROOT / "locked.json").read_text()) == {
        p.as_posix(): checksum(p) for p in paths
    }


def counts(indices, n):
    offsets = n * np.arange(len(indices))[:, None]
    return (
        np.bincount((indices + offsets).ravel(), minlength=n * len(indices))
        .reshape(-1, n)
        .astype("i")
    )


def boot_stat(x, pi, xi, starts):
    # Sort once per motor and method. Collapse exactly duplicated panel rows,
    # then accumulate their joint empirical masses across the sorted support.
    rows, groups = np.unique(x, axis=0, return_inverse=True)
    panel_mass = counts(groups.ravel()[pi], len(rows))
    avg = ((starts @ rows.T) * panel_mass).sum(-1) / 4800
    ranks = rows.ravel().argsort()
    ordered = rows.ravel()[ranks]
    count = len(pi)
    lower = np.empty(count)
    for b in range(0, count, 256):
        block = slice(b, b + 256)
        mass = (panel_mass[block, :, None] * starts[block, None, :]).reshape(
            len(pi[block]), -1
        )
        cumulative = mass[:, ranks].cumsum(axis=1, dtype=np.int32)
        np.minimum(cumulative, 480, out=cumulative)
        portion = np.diff(cumulative, prepend=np.int32(0), axis=1)
        lower[block] = portion @ ordered / 480
    # Spot-check weighted CDF against explicit Cartesian resampling.
    for j in [0, 10, count - 1]:
        sample = x[np.ix_(pi[j], xi[j])]
        eq([avg[j], lower[j]], [sample.mean(), tail(sample.ravel())], "resampling")
    return np.stack((avg, lower), axis=-1)


def intervals(net, cell):
    rng = np.random.default_rng(369510000 + cell)
    draws = np.zeros((10000, 3, 2))
    for motor in net[:, :4]:
        p = rng.integers(0, 24, (10000, 24))
        x = rng.integers(0, 200, (10000, 200))
        starts = counts(x, 200)
        score = np.stack([boot_stat(m, p, x, starts) for m in motor], axis=1)
        draws += (score[:, :1] - score[:, 1:]) / 3
    return np.quantile(draws, [0.025 / 24, 1 - 0.025 / 24], axis=0)


def table(name, keys, n):
    result = {}
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = tuple(
                float(r[f]) if f in ("price", "sigma", "lag", "seed") else r[f]
                for f in keys
            )
            assert k not in result, (name, k)
            result[k] = r
    assert len(result) == n, name
    return result


def main(bootstrap, calibration_only):
    sanity()
    obs = inputs()
    check_locks()
    plans = [
        check_plans(lag, verify_ledger(lag, 1, obs), verify_ledger(lag, 2, obs))
        for lag in (0, 1)
    ]
    print("Verified locks and 3024 panel nominations, final choices and bills")
    if calibration_only:
        return
    cells = table("cells.csv", ("lag", "sigma", "price", "mode", "method"), 140)
    motors = table(
        "motors.csv", ("lag", "sigma", "price", "mode", "method", "seed"), 420
    )
    tests = table("tests.csv", ("lag", "sigma", "reference", "endpoint"), 24)
    fields = ["mean", "tail", "panel_tail", "gap", "bills", "order_rate", "calibration"]
    for c in range(4):
        l, shock = divmod(c, 2)
        sigma = shock * 0.4
        raw = verify_ledger(l, 3 + shock, obs)
        for price, mode, p in CONDITIONS:
            net, stats, details = evaluate(
                raw,
                plans[l]["choice"][:, p],
                plans[l]["bills"][:, p],
                price,
                plans[l]["nominee"][:, p],
            )
            for key, point in zip(NAMES, stats):
                tag = (l, sigma, price, mode, key)
                for f, motor_seed in enumerate(SEEDS):
                    mrow = motors.pop(tag + (motor_seed,))
                    extra = fields + [
                        "nominated",
                        "retained",
                        "physical",
                        "online_fee",
                        "gap_excl_calibration",
                    ]
                    eq(
                        [float(mrow[x]) for x in extra],
                        details[f, NAMES.index(key)],
                        (tag, motor_seed),
                    )
                row = cells.pop(tag)
                eq([float(row[x]) for x in fields], point, tag)
            if mode != "primary":
                continue
            if bootstrap:
                limits = intervals(net, c)
            for j, ref in enumerate(("flat", "grid", "never")):
                for ix, ep in enumerate(("mean", "tail")):
                    tag = (l, sigma, ref, ep)
                    row = tests.pop(tag)
                    eq(float(row["difference"]), stats[0, ix] - stats[j + 1, ix], tag)
                    ci = [float(row[k]) for k in ("lower", "upper")]
                    assert np.isfinite(ci).all() and ci[0] <= ci[1]
                    if bootstrap:
                        eq(ci, limits[:, j, ix], tag)
        print("PASS cell", c, "bootstrap", bootstrap, flush=True)
    assert not cells and not motors and not tests
    print(
        "PASS 420 motor rows, 140 cells, 24 primary differences, bootstrap", bootstrap
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap", action="store_true")
    p.add_argument("--calibration-only", action="store_true")
    args = p.parse_args()
    main(args.bootstrap, args.calibration_only)
