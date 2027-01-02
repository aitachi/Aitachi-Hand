"""Retrospective sensitivity analysis, reusing exactly the B5 trajectories."""

from fork import run
import pandas as pd
import numpy as np
import train as tr
from analyze import inference


def repeat():
    raw = tr.rollout
    panels = []

    def record(task, w, panel, shift=False, record=True):
        val = raw(task, w, panel, shift, record)
        if not record:
            panels.append(val.cpu().numpy())
        return val

    tr.rollout = record
    try:
        for task in tr.TASKS:
            run(task)
    finally:
        tr.rollout = raw
    return np.stack(panels).reshape(3, 4, 2, 3, 24, 8, 512)


def main():
    p = repeat()
    shuf = p.transpose(0, 1, 3, 4, 5, 2, 6).reshape(-1, 2, 512)
    old = pd.read_csv("fork.csv")
    np.testing.assert_allclose(
        shuf.mean(-1), old[["selection", "evaluation"]], atol=1e-6
    )
    sel, ev = p[:, :, 0], p[:, :, 1].mean(-1)
    ref = (
        pd.read_csv("choices.csv")
        .query("rule=='locked_fixed'")
        .set_index(["task", "update", "algo", "seed"])
    )
    idx = pd.MultiIndex.from_product(
        [tr.TASKS, [1, 16, 64, 128], tr.ALG, range(3100, 3124)], names=ref.index.names
    )
    base = ref.loc[idx, "realized"].values.reshape(ev.shape[:-1])
    rows = []
    for n in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
        blocks = sel.reshape(*sel.shape[:-1], -1, n).mean(-1)
        pick = blocks.argmax(-2)
        score = np.take_along_axis(ev, pick, axis=-1).mean(-1) - base
        rows.append(
            dict(
                episodes=n,
                **inference(score.mean((0, 1, 2))),
                **{f"u{j}": x for j, x in zip([1, 16, 64, 128], score.mean((0, 2, 3)))},
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv("nested.csv", index=False)
    print(out[["episodes", "delta", "lo", "hi", "u1", "u128"]].to_string(index=False))


if __name__ == "__main__":
    main()
