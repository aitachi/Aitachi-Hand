"""Replay all new compact and neural endpoints, including unselected candidates."""

from pathlib import Path
import numpy as np
import torch as t
import pandas as pd
import train as tr
from check_neural import replay


def verify(task, w, ids, shift, ref):
    p = tr.random_panel(task, ids, 128, 512, 1)
    episodes = tr.rollout(task, t.tensor(w, device="cuda"), p, shift, False)
    obs = t.stack(tr.stats(episodes), -1).cpu().numpy()
    np.testing.assert_allclose(
        obs.reshape(-1, 2), ref.reshape(-1, 2), rtol=0, atol=2e-6
    )
    return obs.size // 2


def main():
    replay()
    count = 0

    def load(p):
        return pd.read_csv(p)[["final", "tail"]].values

    count += verify(
        "cart",
        np.load("absorbing/weights.npy"),
        range(8100, 8124),
        False,
        load("absorbing/results.csv"),
    )
    assert count == 288
    for p in sorted(Path("reselection/panels").glob("*.npz")):
        with np.load(p) as data:
            count += verify(
                str(data["task"]),
                data["weights"],
                list(map(int, data["seeds"])),
                False,
                data["scores"],
            )
    assert count == 5472
    for stage, first in [("test", 9800), ("shift", 9900)]:
        for task in tr.TASKS:
            root = Path("reselection/fresh") / stage
            w = np.load(root / (task + ".npy"))
            count += verify(
                task,
                w,
                range(first, first + 24),
                stage == "shift",
                load(root / (task + ".csv")),
            )
    assert count == 8928
    print("Additional compact endpoints", count)
    print("Neural endpoints", 2320)
    print("Nominal slots", (count + 2320) * 1048576)


if __name__ == "__main__":
    main()
