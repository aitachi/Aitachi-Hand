"""Additional matched negative controls and sensitivity checks for strict CEM."""

import json
import os
from pathlib import Path
import numpy as np
import multiprocessing as mp

os.environ["GRIP_FAST"] = "1"
from grip_train import Grip, policy, OUT
from envs.coin_v2 import controller


def evaluate(job):
    name, seed = job
    if not hasattr(evaluate, "cache"):
        evaluate.cache = {}
    if name not in evaluate.cache:
        evaluate.cache[name] = Grip(
            horizon=150, jitter=2.0 if name == "jitter2" else 1.0
        )
    g = evaluate.cache[name]
    e = g.env
    c = e.core
    assert np.allclose(c.model.geom_friction[list(e.palm) + [e.coin], 0], 1.2)
    c.model.opt.timestep = 0.002
    c.frame_skip = 10
    obs, _ = g.reset(seed=seed)
    if name == "fine_dt":
        c.model.opt.timestep = 0.001
        c.frame_skip = 20
    rng = np.random.default_rng(seed)
    if name in ("zero", "random", "legacy"):
        for _ in range(150):
            a = {
                "zero": lambda: np.zeros(16),
                "random": lambda: rng.uniform(-1, 1, 16),
                "legacy": lambda: controller(e),
            }[name]()
            _, _, done, tr, info = e.step(a)
            if done or tr:
                break
    else:
        act = policy("cem", 11)
        while True:
            obs, _, done, tr, info = g.step(act(obs))
            if done or tr:
                break
    assert not c.data.qfrc_applied.any() and not c.data.xfrc_applied.any()
    return dict(
        case=name,
        seed=seed,
        ok=bool(info["is_success"]),
        steps=e.step_count,
        deg=float(-info["spin_deg"]),
        drop=bool(info["drop"]),
    )


if __name__ == "__main__":
    with mp.Pool(5) as pool:
        rows = pool.map(
            evaluate,
            [
                (n, s)
                for n in ("zero", "random", "legacy", "replay", "fine_dt", "jitter2")
                for s in range(30000, 30100)
            ],
        )
    original = json.loads((OUT / "cem_11.eval").read_text())
    replay = [r for r in rows if r["case"] == "replay"]
    print(
        "paired matches", sum(a["ok"] == b["strict"] for a, b in zip(replay, original))
    )
    (OUT / "controls.json").write_text(json.dumps(rows, indent=1))
