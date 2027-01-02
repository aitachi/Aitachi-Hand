"""B16. Train independent tuning panels or audit frozen selections. No automatic chaining."""

import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASKS = ["pendulum", "cart", "servo"]
ALG = ["ppo", "a2c", "trpo"]
ARMS = ["mse", "score", "trajectory", "mid", "variance", "shrink", "direction", "veto"]
SEEDS = np.arange(9500, 9572)
PANELS = 12
SIZE = 6
TRAIN_HASH = hashlib.sha256(
    (ROOT / "train.py").read_bytes().replace(b"\r\n", b"\n")
).hexdigest()


def index_scores(df, task, ids):
    idx = pd.MultiIndex.from_product(
        [[task], ALG, ids, ARMS], names=["task", "algo", "seed", "arm"]
    )
    assert len(df) == len(idx)
    result = df.set_index(idx.names, verify_integrity=True).reindex(idx)
    assert np.isfinite(result[["final", "tail"]].values).all()
    return result.reset_index()


def train(chunk):
    # Import only the designated archived source, no Python cache outside this directory.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("paper_b_train", ROOT / "train.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    assert (tr.TASKS, tr.ALG, tr.ARMS, tr.H, tr.B, tr.D) == (
        TASKS,
        ALG,
        ARMS,
        64,
        128,
        8,
    )
    assert chunk > 0 and chunk % SIZE == 0 and len(SEEDS) % chunk == 0
    cuda = tr.t.cuda
    print(tr.t.__version__, cuda.get_device_name(), TRAIN_HASH, flush=True)
    for task in TASKS:
        for start in range(0, len(SEEDS), chunk):
            ids = SEEDS[start : start + chunk].tolist()
            paths = [HERE / "panels" / f"{task}_{s}.npz" for s in ids[::SIZE]]
            existing = [path.exists() for path in paths]
            for path, exists in zip(paths, existing):
                if exists:
                    with np.load(path, allow_pickle=False) as archive:
                        assert archive["source"].item() == TRAIN_HASH
            if all(existing):
                print("reuse", task, ids[0], flush=True)
                continue
            cuda.reset_peak_memory_stats()
            tic = time.perf_counter()
            rows, curves, w = tr.batch(task, ids, False)
            scores = index_scores(pd.DataFrame(rows), task, ids)
            h = pd.DataFrame(curves)
            assert len(h) == 24 * chunk * 8 and set(h.updates) == set(
                range(16, 129, 16)
            )
            assert h.query("algo=='trpo'").kl.max() < 0.01001
            assert w.shape == (3, chunk, 8, 8) and np.isfinite(w).all()
            scores = scores[["final", "tail"]].to_numpy().reshape(3, chunk, 8, 2)
            for j, path in enumerate(paths):
                if existing[j]:
                    continue
                sl = slice(j * SIZE, (j + 1) * SIZE)
                path.parent.mkdir(exist_ok=True)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        task=task,
                        seeds=ids[sl],
                        source=TRAIN_HASH,
                        scores=scores[:, sl],
                        weights=w[:, sl],
                        updates=128,
                        episodes=128,
                        horizon=64,
                        eval_episodes=512,
                    )
                tmp.replace(path)
            print(
                task,
                ids[0],
                ids[-1],
                f"{time.perf_counter() - tic:.2f}s",
                int(cuda.max_memory_allocated() / 1e6),
                "MB",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "analyze", "smoke"])
    parser.add_argument(
        "--chunk", type=int, choices=[6, 12, 18, 24, 36, 72], default=24
    )
    args = parser.parse_args()
    if args.command == "train":
        train(args.chunk)
    else:
        sys.dont_write_bytecode = True
        from analysis_b16 import main

        main(args.command == "smoke")
