"""Sensitivity of Panel C to seed, geometry and friction strata."""

from pathlib import Path

import numpy as np

from cg import write
from cg_stats import DIAM, SEEDS, read, valid


def run():
    arms = {}
    for label in ["sensor", "mount", "clean", "default", "control", "control_default"]:
        expected = [
            [d, j, 830000 + d * 100 + j * 10 + i]
            for d in DIAM
            for j in range(5)
            for i in range(3)
        ]
        values = []
        for seed in SEEDS[: 1 if label.startswith("control") else 10]:
            rows = read(f"stress_{label}_{seed}")
            assert [v["case"] for v in rows] == expected
            assert all(v["ok"] == valid(v) for v in rows)
            values.append([v["ok"] for v in rows])
        arms[label] = np.array(values, dtype=int).reshape(-1, 7, 5, 3)
    a, b, c, d = [arms[v] for v in ("sensor", "mount", "clean", "default")]
    assert all(np.array_equal(v[:, :, 0], a[:, :, 0]) for v in [b, c, d])
    result = {
        k: {"hits": int(v.sum()), "by_friction": v.sum((0, 1, 3)).tolist()}
        for k, v in arms.items()
    }
    for k, v in [
        ("selector_vs_online", a - b),
        ("online_after_selection", c - a),
        ("interaction", c - a - b + d),
        ("actor", c - arms["control"]),
    ]:
        rng = np.random.default_rng(151)
        x = v.mean((2, 3))
        s = rng.integers(10, size=(50000, 10, 1))
        j = rng.integers(7, size=(50000, 1, 7))
        result[k] = {
            "delta": float(v.mean() * 100),
            "ci": np.quantile(x[s, j].mean((1, 2)) * 100, [0.025, 0.975]).tolist(),
            "seed": (100 * x.mean(1)).tolist(),
            "diameter": (100 * x.mean(0)).tolist(),
            "friction": (100 * v.mean((0, 1, 3))).tolist(),
            "held": float(100 * x[:, 3:].mean()),
            "drop_friction": [
                float(100 * np.delete(v, i, axis=2).mean()) for i in range(5)
            ],
            "scene_sign": [int(np.sum(np.sign(v.sum(0)) == u)) for u in [-1, 0, 1]],
        }
    return result


if __name__ == "__main__":
    write(Path(__file__).parent / "cross_task" / "history.json", run())
