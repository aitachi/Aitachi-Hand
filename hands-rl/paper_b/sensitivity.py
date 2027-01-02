"""Post hoc, CPU-only diagnostics. Run from anywhere with numpy and pandas."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sensitivity"
SEED = 761
REPS = 50000
N = 24
TASKS = ["cart", "pendulum", "servo"]
ALGOS = ["a2c", "ppo", "trpo"]
UPDATES = [1, 16, 64, 128]
ARMS = ["mse", "score", "trajectory", "mid", "variance", "shrink", "direction", "veto"]
KEYS = ["task", "algo", "seed"]
FORK = KEYS + ["update"]
BANDS = [0, 1e-6, 1e-4, 1e-3]
# Seeding matches analyze.py. Each resampled index includes every task, arm
# and checkpoint in that training-seed block, preserving shared evaluation.
DRAW = np.random.default_rng(SEED).integers(N, size=(REPS, N))


def read(path):
    return pd.read_csv(ROOT / path)


def checked_index(df, expected):
    idx = pd.MultiIndex.from_product(expected.values(), names=list(expected))
    z = df.set_index(list(expected), verify_integrity=True)
    assert len(z) == len(idx) and idx.isin(z.index).all()
    assert np.isfinite(z.select_dtypes("number").values).all()
    return z.reindex(idx)


def interval(bootstrap):
    return np.quantile(bootstrap, [0.025, 0.975])


def cluster(series, point_weight=True):
    """Resample all 24 seeds jointly. Abort on empty strata."""
    by = series.groupby(level="seed").agg(["sum", "count"])
    assert len(by) == N and by["count"].min() > 0, (
        "Unexpected empty seed after filtering"
    )
    sums = by["sum"].to_numpy()
    den = by["count"].to_numpy()
    means = sums / den
    if point_weight:
        bootstrap = sums[DRAW].sum(1) / den[DRAW].sum(1)
        estimate = sums.sum() / den.sum()
    else:
        bootstrap = means[DRAW].mean(1)
        estimate = means.mean()
    lo, hi = interval(bootstrap)
    return dict(
        n_seed=len(by),
        n_pairs=len(series),
        min_pairs_seed=den.min(),
        max_pairs_seed=den.max(),
        delta=estimate,
        lo=lo,
        hi=hi,
        positive_seed_means=int((means > 0).sum()),
    )


def write(filename, rows):
    pd.DataFrame(rows).to_csv(OUT / filename, index=False, lineterminator="\n")


def sign(v, eps):
    return np.where(v > eps, 1, np.where(v < -eps, -1, 0))


def fork_checks(locked):
    expected = dict(
        task=TASKS, algo=ALGOS, seed=range(3100, 3124), update=UPDATES, arm=ARMS
    )
    fork = checked_index(read("fork.csv"), expected).unstack("arm")
    a = fork.evaluation.mse - fork.evaluation.score
    b = fork.selection.mse - fork.selection.score
    mask = fork.mse.mse < fork.mse.score
    assert len(a) == 864 and mask.sum() == 803
    idx = a.index.to_frame(index=False)
    task = a.index.get_level_values("task")
    update = a.index.get_level_values("update")
    cuts = {
        "all": np.ones(len(a), dtype=bool),
        "without_first": update != 1,
        "without_cart_first": (task != "cart") | (update != 1),
        "without_cart_or_first": (task != "cart") & (update != 1),
    }
    for field, levels in [("task", TASKS), ("algo", ALGOS), ("update", UPDATES)]:
        for val in levels:
            cuts[f"{field}={val}"] = a.index.get_level_values(field) == val
    cr = []
    for name, cut in cuts.items():
        for panel, d in [("evaluation", a), ("selection", b)]:
            x = d[mask & cut]
            for weighting in ["point", "seed"]:
                cr.append(
                    dict(
                        subset=name,
                        panel=panel,
                        weight=weighting,
                        eligible=int(cut.sum()),
                        **cluster(x, weighting == "point"),
                    )
                )
    write("conditional.csv", cr)
    # Coefficients for the two methods are fixed for this diagnostic.
    # "selection" was never used to choose the mse-versus-score pair.
    tally = []
    concordance = []
    for eps in BANDS:
        first, second = sign(b[mask], eps), sign(a[mask], eps)
        for panel, labels in [("evaluation", second), ("selection", first)]:
            w = int((labels > 0).sum())
            l = int((labels < 0).sum())
            t = int((labels == 0).sum())
            assert w + l + t == 803
            if panel == "evaluation" and eps == 0:
                assert (w, l, t) == (340, 437, 26)
            if panel == "evaluation" and eps == 1e-4:
                assert (w, l, t) == (90, 148, 565)
            net = cluster(pd.Series(labels, index=a[mask].index))
            tally.append(
                dict(
                    panel=panel,
                    band=eps,
                    wins=w,
                    losses=l,
                    inside=t,
                    win_minus_loss_fraction=net["delta"],
                    lo=net["lo"],
                    hi=net["hi"],
                )
            )
        row = dict(band=eps)
        for x, c in [(-1, "loss"), (0, "inside"), (1, "win")]:
            for y, k in [(-1, "loss"), (0, "inside"), (1, "win")]:
                row[c + "_" + k] = int(((first == x) & (second == y)).sum())
        assert sum(list(row.values())[1:]) == 803
        row["opposite"] = int((first * second < 0).sum())
        row["one_inside"] = int(((first == 0) ^ (second == 0)).sum())
        concordance.append(row)
    write("bands.csv", tally)
    write("concordance.csv", concordance)

    # Score the original selection once, then omit groups without reselection.
    # In ties np.argmax preserves the original order in fork.csv.
    select = fork.selection[ARMS].to_numpy()
    evaluate = fork.evaluation[ARMS].to_numpy()
    winners = select.argmax(1)
    ref = idx.merge(
        locked[["task", "algo", "fixed"]],
        on=["task", "algo"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    assert idx.equals(ref[FORK])
    baseline = ref.fixed.map(ARMS.index).to_numpy()
    ids = np.arange(len(a))
    split = pd.Series(evaluate[ids, winners] - evaluate[ids, baseline], index=a.index)
    archived = (
        read("choices.csv")
        .query("rule=='split_return'")
        .set_index(FORK)
        .reindex(a.index)
    )
    np.testing.assert_allclose(split, archived.vs_fixed, atol=1e-14, rtol=0)
    cuts["without_cart"] = task != "cart"
    cuts["cart_first"] = (task == "cart") & (update == 1)
    rows = [dict(subset=name, **cluster(split[cut])) for name, cut in cuts.items()]
    np.testing.assert_allclose(
        [rows[0][k] for k in ("delta", "lo", "hi")],
        read("decision.csv")
        .query("rule=='split_return'")[["delta", "lo", "hi"]]
        .iloc[0]
        .to_numpy(),
        rtol=0,
        atol=1e-13,
    )
    write("split.csv", rows)
    seeds = []
    for seed in sorted(set(a.index.get_level_values("seed"))):
        take = a.index.get_level_values("seed") == seed
        seeds.append(
            dict(
                seed=seed,
                n_lower=int(mask[take].sum()),
                evaluation=a[mask & take].mean(),
                selection=b[mask & take].mean(),
                split=split[take].mean(),
                split_without_cart_first=split[
                    take & cuts["without_cart_first"]
                ].mean(),
                split_without_cart_or_first=split[
                    take & cuts["without_cart_or_first"]
                ].mean(),
            )
        )
    write("seed_blocks.csv", seeds)


def leaveout(locked):
    rows = []
    for stage, start in [("test", 3100), ("shift", 4100)]:
        expected = dict(task=TASKS, algo=ALGOS, seed=range(start, start + N))
        d = checked_index(read(f"{stage}/differences.csv"), expected)
        raw = pd.concat([read(f"{stage}/{k}.csv") for k in TASKS])
        checked_index(raw, dict(**expected, arm=ARMS))
        joined = raw.merge(locked, on=["task", "algo"], validate="many_to_one")

        def arm(role):
            return (
                joined[joined.arm == joined[role]]
                .set_index(KEYS)
                .reindex(d.index)
                .final
            )

        np.testing.assert_allclose(
            arm("dynamic") - arm("fixed"), d.final, rtol=0, atol=1e-14
        )
        for field, groups in [("none", ["all"]), ("task", TASKS), ("algo", ALGOS)]:
            for name in groups:
                kept = (
                    d if field == "none" else d[d.index.get_level_values(field) != name]
                )
                result = cluster(kept.final, False)
                if field == "none":
                    old = read(f"{stage}/summary.csv").query("task=='all'").iloc[0]
                    np.testing.assert_allclose(
                        [result[k] for k in ("delta", "lo", "hi")],
                        [old.delta, old.lo, old.hi],
                        rtol=0,
                        atol=1e-13,
                    )
                rows.append(
                    dict(
                        stage=stage,
                        exclude_by=field,
                        excluded="none" if field == "none" else name,
                        **result,
                    )
                )
    write("leaveout.csv", rows)


def panel(stage, first, n):
    d = pd.concat([read(f"{stage}/{task}.csv") for task in TASKS])
    x = checked_index(
        d, dict(task=TASKS, algo=ALGOS, seed=range(first, first + n), arm=ARMS)
    )
    return x.final.to_numpy().reshape(9, n, 8)


def tune_bootstrap(locked):
    """Exploratory intervals. Discontinuous argmax over six draws need not be regular."""
    tune = panel("tune", 2100, 6)
    pairs = locked.set_index(["task", "algo"])
    cells = [(task, algo) for task in TASKS for algo in ALGOS]
    stages = []
    stability = []
    for i, (stage, first) in enumerate([("test", 3100), ("shift", 4100)]):
        score = panel(stage, first, N)
        rg1, rg2 = np.random.SeedSequence(817 + i).spawn(2)
        ti = np.random.default_rng(rg1).integers(6, size=(REPS, 6))
        ei = np.random.default_rng(rg2).integers(N, size=(REPS, N))
        fixed_ok = []
        dynamic_ok = []
        paired = np.zeros(REPS)
        tune_only = np.zeros(REPS)
        archived = np.zeros(N)
        for j, (task, algo) in enumerate(cells):
            f0, d0 = [
                ARMS.index(pairs.loc[(task, algo), a]) for a in ("fixed", "dynamic")
            ]
            means = tune[j].mean(0)
            assert f0 == np.argmax(means[:4]) and d0 == 4 + np.argmax(means[4:])
            means = tune[j][ti].mean(1)
            f = np.argmax(means[:, :4], axis=1)
            d = 4 + np.argmax(means[:, 4:], axis=1)
            fixed_ok.append(f == f0)
            dynamic_ok.append(d == d0)
            paired += (score[j][ei, d[:, None]] - score[j][ei, f[:, None]]).mean(1) / 9
            tune_only += (score[j].mean(0)[d] - score[j].mean(0)[f]) / 9
            archived += (score[j, :, d0] - score[j, :, f0]) / 9
            freq = np.bincount(f, minlength=8) + np.bincount(d, minlength=8)
            assert freq[:4].sum() == freq[4:].sum() == REPS
            stability.append(
                dict(
                    stage=stage,
                    task=task,
                    algo=algo,
                    fixed=ARMS[f0],
                    dynamic=ARMS[d0],
                    fixed_match=(f == f0).mean(),
                    dynamic_match=(d == d0).mean(),
                    paired_match=((f == f0) & (d == d0)).mean(),
                    **dict(zip(ARMS, freq / REPS)),
                )
            )
            # Verify indexing against literal pairs from two bootstrap draws.
            for r in (0, REPS - 1):
                x = tune[j][ti[r]].mean(0)
                assert f[r] == x[:4].argmax() and d[r] == 4 + x[4:].argmax()
        old = read(f"{stage}/summary.csv").query("task=='all'").iloc[0]
        np.testing.assert_allclose(archived.mean(), old.delta, rtol=0, atol=1e-14)
        F, D = np.stack(fixed_ok), np.stack(dynamic_ok)
        for mode, sample in [
            ("evaluation_only", archived[ei].mean(1)),
            ("tuning_only", tune_only),
            ("joint", paired),
        ]:
            lo, hi = interval(sample)
            stages.append(
                dict(
                    stage=stage,
                    mode=mode,
                    draws=REPS,
                    locked_delta=archived.mean(),
                    bootstrap_mean=sample.mean(),
                    lo=lo,
                    hi=hi,
                    positive_fraction=(sample > 0).mean(),
                    fixed_match=F.mean() if mode != "evaluation_only" else 1.0,
                    dynamic_match=D.mean() if mode != "evaluation_only" else 1.0,
                    pair_match=(F & D).mean() if mode != "evaluation_only" else 1.0,
                    all_9_pairs_match=(F & D).all(0).mean()
                    if mode != "evaluation_only"
                    else 1.0,
                )
            )
    write("tuning.csv", stages)
    write("stability.csv", stability)


def enumerate_tuning(locked):
    """Cross-check Monte Carlo selection frequencies on all 6**6 ordered samples."""
    keys = pd.MultiIndex.from_product([TASKS, ALGOS], names=["task", "algo"])
    exact = locked.set_index(["task", "algo"]).reindex(keys)
    ti = np.indices((6,) * 6).reshape(6, -1).T
    tune = panel("tune", 2100, 6)
    # Different implementation from the joint simulation, aggregated by counts.
    freq = (ti[:, :, None] == np.arange(6)).sum(1)
    scores = np.einsum("bs,jsa->jba", freq, tune)
    F = scores[:, :, :4].argmax(2) == exact.fixed.map(ARMS.index).to_numpy()[:, None]
    D = (scores[:, :, 4:].argmax(2) + 4) == exact.dynamic.map(ARMS.index).to_numpy()[
        :, None
    ]
    rows = [
        dict(
            ordered_draws=len(ti),
            fixed_match=F.mean(),
            dynamic_match=D.mean(),
            pair_match=(F & D).mean(),
            all_9_pairs_match=(F & D).all(0).mean(),
        )
    ]
    mc = read("sensitivity/tuning.csv").query("mode=='joint'")
    for k in ("fixed_match", "dynamic_match", "pair_match", "all_9_pairs_match"):
        assert (mc[k] - rows[0][k]).abs().max() < 0.01
    write("tuning_exact.csv", rows)


def main():
    OUT.mkdir(exist_ok=True)
    locked = read("locked.csv")
    checked_index(locked, dict(task=TASKS, algo=ALGOS))
    fork_checks(locked)
    leaveout(locked)
    tune_bootstrap(locked)
    enumerate_tuning(locked)
    print(
        "Passed matched-fork, conditional-band, archived main-effect and tuning checks."
    )


if __name__ == "__main__":
    main()
