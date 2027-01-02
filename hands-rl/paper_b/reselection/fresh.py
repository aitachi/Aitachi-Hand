"""B18. Frozen B1 and B16 choices, new paired evaluation. No retuning."""

import sys

sys.dont_write_bytecode = True
import time
import hashlib
import importlib.util
import argparse

import numpy as np
import pandas as pd

from run import HERE, ROOT, ARMS, TASKS, ALG, index_scores, TRAIN_HASH
from analysis_b16 import CELLS, crossed_difference, draws, archived

OUT = HERE / "fresh"
SEEDS = {"test": 9800, "shift": 9900}


def frozen():
    for path, digest in [
        (
            HERE / "choices.csv",
            "fd535701ee961620872eaa62fa68b8eb12cd676a4150f0a4cc52334f4095e37d",
        ),
        (
            ROOT / "locked.csv",
            "dc94f24270dde1c8566df2fb5e1bc7d9aa1b7d57cc71cae4eb652bda41180986",
        ),
    ]:
        assert (
            hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            == digest
        )
    assert (
        TRAIN_HASH == "0f844a794925ebff738a9f40c6192c17ed5faa8496131d08b9d7c52c3c1e113b"
    )
    old = pd.read_csv(ROOT / "locked.csv").set_index(["task", "algo"]).loc[CELLS]
    n = (
        pd.read_csv(HERE / "choices.csv")
        .set_index(["panel", "task", "algo"])
        .loc[[(p, k, a) for p in range(1, 13) for k, a in CELLS]]
    )
    return tuple(
        x[col].map(ARMS.index).to_numpy().reshape(shape)
        for x, shape in [(old, (9,)), (n, (12, 9))]
        for col in ["fixed", "dynamic"]
    )


def read_scores(stage, task):
    root = OUT / stage
    ids = list(range(SEEDS[stage], SEEDS[stage] + 24))
    x = index_scores(pd.read_csv(root / (task + ".csv")), task, ids)
    w = np.load(root / (task + ".npy"))
    assert w.shape == (3, 24, 8, 8) and np.isfinite(w).all()
    curve = pd.read_csv(root / (task + "_curve.csv"))
    assert len(curve) == 24 * 24 * 8 and set(curve.updates) == set(range(16, 129, 16))
    assert np.isfinite(curve.select_dtypes("number").values).all()
    assert curve.query("algo=='trpo'").kl.max() < 0.01001
    for _, group in curve.groupby("updates"):
        index_scores(group.rename(columns={"train": "final", "mse": "tail"}), task, ids)
    return x.final.to_numpy().reshape(3, 24, 8)


def train():
    spec = importlib.util.spec_from_file_location("paper_b_train", ROOT / "train.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    assert (tr.ALG, tr.TASKS, tr.ARMS, tr.H, tr.B) == (ALG, TASKS, ARMS, 64, 128)
    print(tr.t.__version__, tr.t.cuda.get_device_name(), flush=True)
    for stage, start in SEEDS.items():
        root = OUT / stage
        root.mkdir(exist_ok=True, parents=True)
        for task in TASKS:
            marker = root / (task + ".csv")
            if marker.exists():
                read_scores(stage, task)
                print("reuse", stage, task, flush=True)
                continue
            start_time = time.perf_counter()
            rows, h, w = tr.batch(
                task, list(range(start, start + 24)), stage == "shift"
            )
            np.save(root / (task + ".npy"), w)
            tr.write(root / (task + "_curve.csv"), h)
            tmp = marker.with_suffix(".tmp")
            tr.write(tmp, rows)
            tmp.replace(marker)
            read_scores(stage, task)
            print(
                stage,
                task,
                start,
                round(time.perf_counter() - start_time, 2),
                flush=True,
            )


def analyze(lock, smoke=False):
    f0, d0, f, d = lock
    out = []
    raw = []
    for j, (stage, start) in enumerate(SEEDS.items()):
        if smoke:
            score = archived(stage, [3100, 4100][j], 24)
        else:
            score = np.concatenate([read_scores(stage, k) for k in TASKS])
        ref = crossed_difference(score, f0, d0)
        panel = crossed_difference(score, f, d)
        tw, ew = draws(18101 + j)
        for cut in ["none"] + TASKS:
            keep = [i for i, (task, _) in enumerate(CELLS) if task != cut]
            x = panel[:, keep, :].mean(1)
            r = ref[keep].mean(0)
            a = ew @ r
            b = np.einsum("ri,ij,rj->r", tw, x, ew)
            c = b - a
            row = dict(
                stage=stage,
                exclude_task=cut,
                locked_delta=r.mean(),
                delta=x.mean(),
                change=x.mean() - r.mean(),
                positive_panels=int((x.mean(1) > 0).sum()),
            )
            for name, v in [("locked", a), ("joint", b), ("change", c)]:
                row[name + "_lo"], row[name + "_hi"] = np.quantile(v, [0.025, 0.975])
            out.append(row)
            np.testing.assert_allclose(c[0], tw[0] @ (x - r) @ ew[0], atol=1e-13)
            if cut == "none":
                if smoke:
                    prev = (
                        pd.read_csv(HERE / "summary.csv")
                        .query("stage==@stage and excluded=='none'")
                        .iloc[0]
                    )
                    for k in ["locked_delta", "delta", "change"]:
                        np.testing.assert_allclose(row[k], prev[k], atol=1e-13)
                else:
                    for p, i in np.ndindex(12, 24):
                        raw.append(
                            dict(
                                stage=stage,
                                panel=p + 1,
                                seed=start + i,
                                locked_delta=r[i],
                                delta=x[p, i],
                                change=x[p, i] - r[i],
                            )
                        )
    df = pd.DataFrame(out)
    if smoke:
        print(
            "CPU smoke passed. Original B16 paired contrasts recovered, no scores written."
        )
        return
    pd.DataFrame(raw).to_csv(OUT / "crossed.csv", index=False)
    df.to_csv(OUT / "summary.csv", index=False)
    print(df.query("exclude_task=='none'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "analyze", "smoke"])
    a = parser.parse_args()
    choices = frozen()
    if a.command == "train":
        train()
    else:
        analyze(choices, smoke=a.command == "smoke")
