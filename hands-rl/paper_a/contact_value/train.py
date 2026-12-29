"""Train one round only. The gate is fitted separately from the motor policies."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch as t

from motors import off_policy, on_policy
from servo import paired


def run(seed, tasks, reps, width, n, epochs, batch=16384):
    t.manual_seed(seed)
    keys = t.tensor(tasks).repeat_interleave(reps)
    w, c, kl = on_policy(keys, width, epochs)
    z, d = off_policy(keys, width, epochs, batch)
    assert kl.max() <= 0.010001
    w = t.cat([w, z])
    task = keys.repeat(5)
    t.manual_seed(seed + 100000)
    data = paired(task, w, n)
    data.update(
        task=task,
        w=w,
        curve=t.cat([c, d]),
        method=t.arange(5).repeat_interleave(len(keys)),
        seed=task * 0 + seed,
        kl=kl,
    )
    arrays = {k: v.cpu().numpy() for k, v in data.items()}
    assert all(np.isfinite(x).all() for x in arrays.values())
    return arrays


def job(mode, i, width):
    assert width >= 128
    if mode == "fit":
        assert 1 <= i <= 20
        if i > 1:
            assert Path(f"runs/review{i - 1}.md").exists()
        args = (6100 + i, [0, 1, 2, 3], 3, width, 96, 24)
    elif mode == "dev":
        assert i == 0
        args = (6200, [4, 5], 12, width, 192, 24)
    elif mode == "scale":
        assert i in (0, 1) and Path("lock.json").exists()
        args = (7200 + i, [6, 7, 8], 3 if i == 0 else 6, width, 192, 96, 32768)
    elif mode == "hold":
        assert 1 <= i <= 24 and Path("lock.json").exists()
        args = (6400 + i, [6, 7, 8], 1, width, 192, 24)
    else:
        raise ValueError(mode)
    t.set_default_device("cuda")
    t.cuda.set_per_process_memory_fraction(
        0.75 if t.cuda.get_device_properties(0).total_memory < 12e9 else 0.45
    )
    target = Path(f"runs/{mode}{i}.npz")
    assert not target.exists(), target
    t.cuda.synchronize()
    log = target.with_suffix(".log")
    with log.open("w") as out:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            stdout=out,
        )
        start = time.perf_counter()
        try:
            data = run(*args)
            t.cuda.synchronize()
        finally:
            elapsed = time.perf_counter() - start
            proc.terminate()
            proc.wait()
    raw = np.loadtxt(log, delimiter=",", ndmin=2)
    info = {
        "seconds": elapsed,
        "width": width,
        "gpu": t.cuda.get_device_name(),
        "version": str(t.__version__),
        "steps": len(data["w"]) * width * args[5] * 32,
        "avg": raw[:, 0].mean(),
        "median": np.median(raw[:, 0]),
        "high": (raw[:, 0] >= 95).mean(),
        "temp": raw[:, 2].max(),
        "memory": t.cuda.max_memory_allocated() / 2**20,
    }
    print(mode, i, json.dumps(info), flush=True)
    print(data["curve"].reshape(5, -1, 24).mean(1)[:, [0, -1]])
    np.savez_compressed(target, **data, smi=raw, meta=json.dumps(info))


if __name__ == "__main__":
    job(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
