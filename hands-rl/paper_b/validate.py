"""Read saved policies, independently replay scores and verify experimental units."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch as t
import train as tr
from analyze import locked, load


def check():
    locked()
    for stage, (start, n) in tr.STAGES.items():
        d = load(stage)
        load(stage, True)
        for task in tr.TASKS:
            w = t.tensor(np.load(f"{stage}/{task}.npy"), device="cuda")
            assert w.shape == (3, n, 8, 8)
            val = tr.rollout(
                task,
                w,
                tr.random_panel(task, range(start, start + n), 128, 512, 1),
                stage == "shift",
                False,
            )
            np.testing.assert_allclose(
                val.mean(-1).cpu().numpy().flatten(),
                d.query("task==@task").final,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                tr.stats(val)[1].cpu().numpy().flatten(),
                d.query("task==@task")["tail"],
                atol=1e-6,
            )
        print(stage, len(d), "policy scores replayed")
    for name, start, cols in [
        ("probes", 5100, ["short", "early", "guarded", "late", "scale", "longer"]),
        ("lag", 6100, ["fixed", "dynamic", "lag", "conservative"]),
        ("horizon", 7100, ["fixed", "dynamic", "lag", "conservative"]),
    ]:
        d = pd.read_csv(f"{name}/results.csv")
        assert not d.duplicated(["task", "algo", "seed", "arm"]).any()
        for task in tr.TASKS if name != "horizon" else ["pendulum"]:
            tr.H = 200 if name == "horizon" else 64
            p = Path(name) / (task + ("_weights" if name == "probes" else "") + ".npy")
            w = t.tensor(np.load(p), device="cuda")
            q = tr.random_panel(
                task, range(start, start + 24), 150 if name == "probes" else 128, 512, 1
            )
            scores = tr.rollout(task, w, q, False, False).mean(-1).cpu().numpy()
            for i, a in enumerate(tr.ALG):
                for j, b in enumerate(cols):
                    x = d.query("task==@task and algo==@a and arm==@b").sort_values(
                        "seed"
                    )
                    np.testing.assert_allclose(scores[i, :, j], x.final, atol=1e-6)
        print(name, len(d), "policy scores replayed")
    assert len(pd.read_csv("probes/picks.csv")) == 216 * 16 * 4
    assert len(pd.read_csv("fork.csv")) == 216 * 4 * 8
    assert len(pd.read_csv("horizon/gym.csv")) == 288 * 32
    for p in Path(".").glob("*/*.npy"):
        assert np.isfinite(np.load(p)).all()
    print("All numerical checks passed")


if __name__ == "__main__":
    check()
