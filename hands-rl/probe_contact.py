"""Inspect braking losses on development starts or replay the original 100 cases."""

import json
import sys
import numpy as np
from strict_four import OUT, Task, rollout
from train_contact import prior

if __name__ == "__main__":
    if "--legacy" in sys.argv:
        task = Task()
        rows = [
            rollout(task, seed, lambda _: np.zeros(6)) for seed in range(41000, 41100)
        ]
        (OUT / "final/legacy_replay.json").write_text(json.dumps(rows))
    else:
        task = Task(prior(), record=True)
        for seed in range(7600, 7620):
            r = rollout(task, seed, lambda _: np.zeros(6))
            gaps = [g["frame"] for g in task.logs if min(g["loads_N"]) < 0.001]
            print(
                seed, round(r["deg"]), r["steps"], task.e.brake_at, gaps, r["peak_mm"]
            )
