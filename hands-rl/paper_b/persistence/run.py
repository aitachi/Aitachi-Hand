"""Replay B5, replacing only one update per branch and retaining Adam state."""

import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch as t

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import train as tr
from analyze import locked
from fork import broadcast

IDS = list(range(3100, 3124))
FORKS = (1, 16, 64)
HORIZONS = (1, 2, 4, 8, 16)
KEY = ["task", "algo", "seed", "update", "arm"]


def run(task):
    tic = time.perf_counter()
    ids = IDS
    fixed_lut = locked().query("task==@task").set_index("algo")
    fixed = [tr.ARMS.index(fixed_lut.loc[a, "fixed"]) for a in tr.ALG]
    experiment = t.arange(8, device="cuda").repeat(3 * len(ids))
    control = t.tensor(fixed, device="cuda").repeat_interleave(len(ids) * 8)
    state = tr.init(ids)
    rows = []
    sim = tr.GraphRollout(task, state[0], tr.random_panel(task, ids, 0, 128, 0), False)

    def advance(old, k, arm):
        z, e, r = sim(old[0], tr.random_panel(task, ids, k, 128, 0))
        adv, _ = tr.critic(z, e, r, arm)
        return tr.update(old, z, e, adv, k)[0]

    # Recompute the reference independently of all continuations.
    refs = {}
    for it in range(max(FORKS) + max(HORIZONS) - 1):
        if it + 1 in FORKS:
            refs[it + 1] = state
        state = advance(state, it, control)
        if it + 1 in [f + max(HORIZONS) - 1 for f in FORKS]:
            refs[(it + 1, "end")] = state
    for f in FORKS:
        state = refs[f]
        eval_panel = tr.random_panel(task, ids, f - 1, 512, 3)
        for h in range(1, 1 + max(HORIZONS)):
            state = advance(state, f + h - 2, experiment if h == 1 else control)
            if h in HORIZONS:
                ret = (
                    tr.rollout(task, state[0], eval_panel, False, False)
                    .mean(-1)
                    .cpu()
                    .numpy()
                )
                assert np.isfinite(ret).all()
                for a, s, k in np.ndindex(ret.shape):
                    rows.append(
                        dict(
                            task=task,
                            algo=tr.ALG[a],
                            seed=ids[s],
                            update=f,
                            arm=tr.ARMS[k],
                            horizon=h,
                            evaluation=ret[a, s, k],
                        )
                    )
        for x, y in zip(state, refs[(f + max(HORIZONS) - 1, "end")]):
            assert t.equal(broadcast(x, fixed), y), "Control state drift"
    out = pd.DataFrame(rows)
    old = pd.read_csv("fork.csv").query("task==@task and update!=128").set_index(KEY)
    obs = out.query("horizon==1").set_index(KEY).evaluation
    assert set(old.index) == set(obs.index) and obs.index.is_unique
    np.testing.assert_array_equal(
        old.evaluation.to_numpy(np.float32), obs.loc[old.index].to_numpy(np.float32)
    )
    print(
        task,
        "B5 and optimizer continuity passed",
        len(out),
        round(time.perf_counter() - tic, 2),
        flush=True,
    )
    return out


if __name__ == "__main__":
    os.chdir(ROOT.parent)
    df = pd.concat([run(task) for task in tr.TASKS], ignore_index=True)
    df.to_csv(ROOT / "branches.csv", index=False)
