"""Single locked-model evaluation. Explicit PPO and reset seed per cluster."""

import sys

import numpy as np
import torch as t

from plant import replay, train


def validate(shard, filename):
    t.set_default_device("cuda")
    t.cuda.set_per_process_memory_fraction(0.22)
    results = []
    for seed in range(5101 + shard, 5125, 3):
        t.manual_seed(seed)
        task = t.arange(7)
        w, curve = train(task)
        t.manual_seed(seed + 510000)
        data = {"w": w, "curve": curve, "task": task, "seed": task * 0 + seed}
        for tag, change in [("", False), ("shift", True)]:
            x, y, s = replay(task, w, change)
            data.update({tag + "x": x, tag + "y": y, tag + "success": s})
        results.append({k: v.cpu().numpy() for k, v in data.items()})
        print(seed, flush=True)
    np.savez_compressed(
        filename,
        **{k: np.stack([r[k] for r in results], 1) for k in results[0]},
        gpu=t.cuda.get_device_name(),
        torch=str(t.__version__),
    )


if __name__ == "__main__":
    validate(int(sys.argv[1]), sys.argv[2])
