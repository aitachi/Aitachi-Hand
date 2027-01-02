"""Hold the policy path and pre-update optimizer state fixed at each fork."""

import time
import torch as t
import numpy as np
import pandas as pd
import train as tr
from analyze import locked


def broadcast(x, chosen):
    return t.stack([row[:, k : k + 1].expand_as(row) for row, k in zip(x, chosen)])


def run(task):
    start = time.perf_counter()
    ids = list(range(3100, 3124))
    picks = locked().query("task==@task").set_index("algo")
    fixed = [tr.ARMS.index(picks.loc[a, "fixed"]) for a in tr.ALG]
    arm = t.arange(8, device="cuda").repeat(3 * len(ids))
    state = tr.init(ids)
    rows = []
    for it in range(128):
        panel = tr.random_panel(task, ids, it, 128, 0)
        if it == 0:
            sim = tr.GraphRollout(task, state[0], panel, False)
        z, e, r = sim(state[0], panel)
        adv, diags = tr.critic(z, e, r, arm)
        state, kl = tr.update(state, z, e, adv, it)
        if it + 1 in [1, 16, 64, 128]:
            assert t.equal(
                r.view(3, 24, 8, 128, 64),
                r.view(3, 24, 8, 128, 64)[:, :, :1].expand(-1, -1, 8, -1, -1),
            )
            samples = [
                tr.rollout(
                    task, state[0], tr.random_panel(task, ids, it, 512, q), False, False
                ).mean(-1)
                for q in [2, 3]
            ]
            measure = (
                t.stack([x.view(3, 24, 8) for x in [*diags, kl, *samples]], -1)
                .cpu()
                .numpy()
            )
            for a, s, m in np.ndindex(3, 24, 8):
                rows.append(
                    dict(
                        task=task,
                        algo=tr.ALG[a],
                        seed=ids[s],
                        update=it + 1,
                        arm=tr.ARMS[m],
                        **dict(
                            zip(
                                [
                                    "mse",
                                    "variance",
                                    "gate",
                                    "kl",
                                    "selection",
                                    "evaluation",
                                ],
                                measure[a, s, m],
                            )
                        ),
                    )
                )
        state = tuple(broadcast(x, fixed) for x in state)
    true = t.tensor(np.load("test/" + task + ".npy"), device="cuda")
    err = (state[0] - broadcast(true, fixed)).abs().max().item()
    print(
        task,
        "max replay error",
        err,
        "seconds",
        time.perf_counter() - start,
        flush=True,
    )
    assert err == 0
    return rows


if __name__ == "__main__":
    rows = []
    for task in tr.TASKS:
        rows.extend(run(task))
    tr.write(tr.Path("fork.csv"), rows)
