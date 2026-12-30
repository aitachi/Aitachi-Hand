"""Robot benchmark at a4c9d3c. One task per process."""

import sys
from pathlib import Path

sys.path.insert(0, "control")
import train, alignment
from algos import ALGO_NAMES, SENSE_ALGOS
from configs import BASE, ENVS_CFG

names = ALGO_NAMES + SENSE_ALGOS + ["branches"]
root = Path("grid")
if __name__ == "__main__":
    j = int(sys.argv[1])
    task = list(ENVS_CFG)[j // 20]
    method = names[j % 20]
    if method == "branches":
        alignment.ROOT = root / "branches"
        alignment.experiment(task, 154)
    else:
        off = method in ("sac", "td3", "sac_tr")
        if off:
            BASE.update(sac_utd=1, td3_utd=1)
        train.run(
            task,
            method,
            "dense",
            154,
            out_root=str(root),
            device_name="cuda" if off else "cpu",
            quiet=True,
        )
    print("DONE", j, task, method, flush=True)
