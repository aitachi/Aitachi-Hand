"""Verify all saved metrics and independently recalculate the 33 archived trajectories."""

import json

import numpy as np

from bare import OUT, score
from bare_train import GROUPS

NAMES = {"fixed": "Fixed", "base": "IK", "ppo": "PPO", "sac": "SAC", "cem": "CEM"}


def read(file):
    return json.loads((OUT / file).read_text())


def audit():
    result = {}
    for method in NAMES:
        seeds = (11,) if method in ("fixed", "base") else (11, 22, 33)
        stats = {}
        for label, (start, n, _, _) in GROUPS.items():
            runs = []
            by_seed = []
            for seed in seeds:
                key = f"{method}_{seed}_{label}"
                rows = read(key + ".json")
                assert [r["sample"] for r in rows] == list(range(start, start + n))
                if label in ("main", "new", "sensor"):
                    with np.load(OUT / (key + ".npz")) as f:
                        x = f["x"]
                        assert (
                            x.shape == (rows[0]["steps"], 43) and np.isfinite(x).all()
                        )
                        assert f["actions"].shape == ((len(x) - 460) // 180, 3)
                        for k, v in score(x).items():
                            np.testing.assert_allclose(v, rows[0][k], atol=1e-7)
                for r in rows:
                    valid = (
                        r["steps"] == 4060
                        and r["clear"]
                        and not r["other"]
                        and r["low_mm"] > 2
                        and r["upright"] > 0.97
                        and 360 <= r["spin"] <= 370
                        and r["speed"] < 0.1
                        and r["slip"] < 0.003
                        and min(r["swaps"]) >= 19
                        and r["alternate"]
                        and r["back"] < 1
                        and r["progress"] > 0
                        and min(r["positive_mJ"]) > 0.05
                        and r["peak"] < 6
                        and r["min_pairs"] >= 2
                    )
                    assert valid == r["ok"], (key, r["sample"])
                runs.extend(rows)
                by_seed.append(sum(r["ok"] for r in rows))
            stats[label] = {
                "passed": sum(by_seed),
                "n": len(runs),
                "by_seed": by_seed,
                "clear": sum(r["clear"] for r in runs),
                "settle_failed": sum(
                    r["speed"] >= 0.1 or r["slip"] >= 0.003 for r in runs
                ),
            }
        result[method] = stats
    for name in ["tray", "flat"]:
        records = read(name + "_sensor.json")
        assert len(records) == 48
        result[name] = {
            "passed": sum(r["ok"] for r in records),
            "clear": sum(r["clear"] for r in records),
        }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    for k, v in audit().items():
        if k in NAMES:
            print(k, [s["by_seed"] for s in v.values()])
        else:
            print(k, v)
