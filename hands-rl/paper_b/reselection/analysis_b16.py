"""NumPy and pandas only. Independent panels crossed with reused holdout seeds."""

import numpy as np
import pandas as pd

from run import (
    ALG,
    ARMS,
    HERE,
    PANELS,
    ROOT,
    SEEDS,
    SIZE,
    TASKS,
    TRAIN_HASH,
    index_scores,
)

REPS = 50000
N = 24
CELLS = [(k, a) for k in TASKS for a in ALG]


def archived(stage, start, n):
    values = []
    ids = range(start, start + n)
    for task in TASKS:
        scores = index_scores(pd.read_csv(ROOT / stage / (task + ".csv")), task, ids)
        values.append(scores.final.to_numpy().reshape(3, n, 8))
    return np.concatenate(values)


def new_panels():
    panels = np.zeros((PANELS, 9, SIZE, 8))
    for p, ids in enumerate(SEEDS.reshape(PANELS, SIZE)):
        for i, task in enumerate(TASKS):
            with np.load(
                HERE / "panels" / f"{task}_{ids[0]}.npz", allow_pickle=False
            ) as d:
                assert d["task"].item() == task and d["source"].item() == TRAIN_HASH
                np.testing.assert_array_equal(d["seeds"], ids)
                assert [
                    int(d[k])
                    for k in ["updates", "episodes", "horizon", "eval_episodes"]
                ] == [128, 128, 64, 512]
                assert d["scores"].shape == (3, 6, 8, 2) and d["weights"].shape == (
                    3,
                    6,
                    8,
                    8,
                )
                assert (
                    np.isfinite(d["weights"]).all() and np.isfinite(d["scores"]).all()
                )
                panels[p, 3 * i : 3 * i + 3] = d["scores"][..., 0]
    return panels


def winners(tune):
    assert tune.shape == (PANELS, 9, 6, 8)
    means = tune.mean(axis=2)
    return means, means[:, :, :4].argmax(-1), 4 + means[:, :, 4:].argmax(-1)


def agreement(ids):
    # Number of distinct panel pairs, then count matching pairs without replacement.
    hist = np.bincount(np.asarray(ids, int))
    n = len(ids)
    return (hist * (hist - 1)).sum() / (n * (n - 1))


def stability(f, d, f0, d0):
    rows = []
    for j, (task, algo) in enumerate(CELLS):
        ff, dd = f[:, j], d[:, j]
        fixed, adaptive = ff == f0[j], dd == d0[j]
        freq = np.bincount(ff, minlength=8) + np.bincount(dd, minlength=8)
        row = dict(
            task=task,
            algo=algo,
            fixed_lock_match=fixed.mean(),
            dynamic_lock_match=adaptive.mean(),
            pair_lock_match=(fixed & adaptive).mean(),
            fixed_between=agreement(ff),
            dynamic_between=agreement(dd),
            pair_between=agreement(ff * 8 + dd),
        )
        rows.append(row | dict(zip(ARMS, freq / PANELS)))
    frame = pd.DataFrame(rows)
    frame.loc[len(frame)] = {"task": "all", "algo": "all"} | frame.mean(
        numeric_only=True
    ).to_dict()
    return frame


def crossed_difference(score, f, d):
    # Each panel uses its nominated arm in every one of the SAME evaluation seeds.
    lookup = score.transpose(0, 2, 1)
    rows = np.arange(9)
    return lookup[rows, d] - lookup[rows, f]


def draws(seed):
    streams = np.random.SeedSequence(seed).spawn(2)
    return tuple(
        np.random.default_rng(s).multinomial(n, np.ones(n) / n, size=REPS) / n
        for s, n in zip(streams, [PANELS, N])
    )


def estimates(stage, score, f, d, f0, d0, smoke):
    ref = crossed_difference(score, f0, d0)
    panel = crossed_difference(score, f, d)
    assert panel.shape == (PANELS, 9, N) and ref.shape == (9, N)
    old = pd.read_csv(ROOT / stage / "summary.csv").query("task=='all'").iloc[0]
    np.testing.assert_allclose(ref.mean(), old.delta, atol=1e-13, rtol=0)
    ids = np.arange(9)
    groups = [("none", "none", ids)]
    for ax, levels in enumerate([TASKS, ALG]):
        for val in levels:
            groups.append(
                (
                    ["task", "algo"][ax],
                    val,
                    [j for j, c in enumerate(CELLS) if c[ax] != val],
                )
            )
    tw, ew = draws(16101 if stage == "test" else 16102)
    results = []
    picks = []
    for omit, excluded, keep in groups:
        x = panel[:, keep, :].mean(1)
        lock = ref[keep].mean(0)
        joint = np.einsum("ri,ij,rj->r", tw, x, ew)
        tuning = tw @ x.mean(1)
        evaluation = ew @ x.mean(0)
        vs_lock = joint - ew @ lock
        np.testing.assert_allclose(joint[0], tw[0] @ x @ ew[0], rtol=0, atol=1e-13)
        if smoke:
            np.testing.assert_allclose(vs_lock, 0, atol=1e-13, rtol=0)
        row = dict(
            stage=stage,
            exclude_by=omit,
            excluded=excluded,
            n_panels=PANELS,
            n_eval=N,
            cells=len(keep),
            locked_delta=lock.mean(),
            delta=x.mean(),
            change=x.mean() - lock.mean(),
            panel_sd=x.mean(1).std(ddof=1),
            positive_panels=int((x.mean(1) > 0).sum()),
        )
        for name, dist in [
            ("joint", joint),
            ("tuning", tuning),
            ("evaluation", evaluation),
            ("change", vs_lock),
        ]:
            row[name + "_lo"], row[name + "_hi"] = np.quantile(dist, [0.025, 0.975])
        results.append(row)
        if omit == "none":
            for p in range(PANELS):
                picks.append(
                    dict(
                        stage=stage,
                        panel=p + 1,
                        delta=x[p].mean(),
                        lock_match_cells=int(((f[p] == f0) & (d[p] == d0)).sum()),
                    )
                )
    return pd.DataFrame(results), pd.DataFrame(picks), panel


def main(smoke=False):
    old = archived("tune", 2100, 6)
    reference = pd.read_csv(ROOT / "locked.csv").set_index(["task", "algo"]).loc[CELLS]
    f0 = reference.fixed.map(ARMS.index).to_numpy()
    d0 = reference.dynamic.map(ARMS.index).to_numpy()
    np.testing.assert_array_equal(old.mean(1)[:, :4].argmax(1), f0)
    np.testing.assert_array_equal(4 + old.mean(1)[:, 4:].argmax(1), d0)
    tune = np.broadcast_to(old, (12, 9, 6, 8)) if smoke else new_panels()
    means, f, d = winners(tune)
    stable = stability(f, d, f0, d0)
    stages = []
    panels = []
    details = {}
    for stage, start in [("test", 3100), ("shift", 4100)]:
        score = archived(stage, start, N)
        result, picks, grid = estimates(stage, score, f, d, f0, d0, smoke)
        stages.append(result)
        panels.append(picks)
        details[stage] = grid.mean(2)
    summary = pd.concat(stages, ignore_index=True)
    panel_effects = pd.concat(panels, ignore_index=True)
    rows = []
    for p, j in np.ndindex(PANELS, 9):
        task, algo = CELLS[j]
        a, b = f[p, j], d[p, j]
        rows.append(
            dict(
                panel=p + 1,
                first_seed=SEEDS[p * SIZE],
                task=task,
                algo=algo,
                fixed=ARMS[a],
                dynamic=ARMS[b],
                fixed_lock=ARMS[f0[j]],
                dynamic_lock=ARMS[d0[j]],
                tuning_delta=means[p, j, b] - means[p, j, a],
                test_delta=details["test"][p, j],
                shift_delta=details["shift"][p, j],
                **dict(zip(ARMS, means[p, j])),
            )
        )
    choices = pd.DataFrame(rows)
    if smoke:
        assert stable.pair_lock_match.eq(1).all() and stable.pair_between.eq(1).all()
        assert summary.change.abs().max() < 1e-13
        print(
            "CPU smoke passed. Original winners recovered. Two-way bootstrap matched the repeated reference. No result files written."
        )
        return
    for filename, frame in [
        ("summary", summary),
        ("choices", choices),
        ("panels", panel_effects),
        ("stability", stable),
    ]:
        assert not frame.isna().any().any()
        frame.to_csv(HERE / (filename + ".csv"), index=False, lineterminator="\n")
    print(
        summary.query("excluded in ['none','pendulum']")[
            [
                "stage",
                "excluded",
                "locked_delta",
                "delta",
                "joint_lo",
                "joint_hi",
                "positive_panels",
            ]
        ].to_string(index=False)
    )
    print(stable.tail(1).iloc[:, :8].to_string(index=False))
