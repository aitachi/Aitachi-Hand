"""ORCA paired packet audit. No inspection of outcomes before the decision lock."""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cap
import cg
import cg_core
import finger_turn
from hx_sense import MATERIALS, OUT, actor, make

cap.HERE = finger_turn.HERE = Path(os.environ.get("ORCA_HOME", str(cap.HERE)))
cg_core.FRICTION = MATERIALS
cg.CACHE = Path(__file__).resolve().parent / 'runs'


def job(key, start=2):
    seed, shape, i, j = key
    case = (28, j, (14900000 if start else 24900000) + seed * 10000 + i * 10 + j)
    policy = actor(OUT / f"joint_{seed}.npz")
    bank = make(28, shape)
    pair = []
    prefix = []
    for paid in (False, True):
        calls = []

        def controller(o, calls=calls, paid=paid):
            t = len(calls)
            calls.append(t)
            if t == start:
                prefix.append(o[:10].copy())
            if i % 2 and t == 5:
                bank.e.configure(23, *MATERIALS[(j + 2) % 6])
            x = o.copy()
            hint = (
                MATERIALS[j]
                if paid and start <= t < 10
                else (1.2, 0.003)
                if start <= t < 10
                else MATERIALS[0]
            )
            x[11:13] = [(hint[0] - 1.1) * 10, (hint[1] - 0.002) * 1000]
            u = policy(x).astype(float)
            u[2] = u[2] * 0.3 - 0.8 * x[2] + 0.43 * x[12]
            return u

        r = bank.run(case, 23, controller)
        if len(calls) <= start:
            prefix.append(np.empty(0))
        pair.append(
            {
                k: r[k]
                for k in (
                    "ok",
                    "spin",
                    "peak",
                    "speed",
                    "guard",
                    "steps",
                    "min_pairs",
                    "clear",
                    "alternate",
                    "swaps",
                )
            }
        )
    assert np.array_equal(*prefix)
    if j == 2:
        assert pair[0] == pair[1]
    return {
        "seed": seed,
        "shape": shape,
        "i": i,
        "j": j,
        "obs": prefix[0].tolist(),
        "pair": pair,
        "nv": bank.e.m.nv,
    }


if __name__ == "__main__":
    cases = [
        (s, k, i, j)
        for s in [11, 22, 33, 44, 55, 66]
        for k in ["round", "oval", "hex"]
        for i in range(4)
        for j in range(6)
    ]
    with Pool(3) as pool, open("runs/hand.jsonl", "x") as f:
        for row in pool.imap(job, cases):
            f.write(json.dumps(row, default=lambda x: x.item()) + "\n")
            f.flush()
