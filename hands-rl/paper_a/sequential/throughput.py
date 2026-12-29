"""Locked sensitivity panel: double rollout width; no query model update."""

import json
import subprocess
import sys
import time

import numpy as np
import torch as t

import plant


def bench(shard, n, deep=False):
    width, epochs = (4096, 128) if deep else (512, 32)
    label = "long" if deep else "wide"
    logname = "util" if deep else "smi"
    t.set_default_device("cuda")
    t.cuda.set_per_process_memory_fraction(0.65 if shard == 0 else 0.39)
    plant.N = width
    t.manual_seed(7900 + shard + 30 * deep)
    tasks = t.arange(4, 7).repeat_interleave(n)
    t.cuda.synchronize()
    with open(f"{logname}{shard}.csv", "w") as log:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
                "-lms",
                "250",
            ],
            stdout=log,
        )
        start = time.perf_counter()
        try:
            w, curve = plant.train(tasks, epochs)
            t.cuda.synchronize()
        finally:
            elapsed = time.perf_counter() - start
            proc.terminate()
            proc.wait()
    raw = np.loadtxt(f"{logname}{shard}.csv", delimiter=",", ndmin=2)
    info = {
        "shard": shard,
        "n": n,
        "gpu": t.cuda.get_device_name(),
        "seconds": elapsed,
        "steps": n * 3 * width * 32 * epochs,
        "peak_mb": t.cuda.max_memory_allocated() / 2**20,
        "mean": raw[:, 0].mean(),
        "median": np.median(raw[:, 0]),
        "at95": (raw[:, 0] >= 95).mean(),
        "max_temp": raw[:, 2].max(),
    }
    print(json.dumps(info), flush=True)
    t.manual_seed(37000 + shard + 30 * deep)
    x, y, s = plant.replay(tasks, w)
    out = {
        k: v.cpu().numpy()
        for k, v in {
            "task": tasks,
            "w": w,
            "curve": curve,
            "x": x,
            "y": y,
            "success": s,
        }.items()
    }
    assert all(np.isfinite(a).all() for a in out.values())
    np.savez_compressed(f"{label}{shard}.npz", **out, info=json.dumps(info))


if __name__ == "__main__":
    bench(int(sys.argv[1]), int(sys.argv[2]), len(sys.argv) > 3)
