"""Audit saved rollouts and paired success counts without loading policy weights."""

import json

import numpy as np

from air_turn import OUT, score

GROUPS = {
    "main": (100, 170000),
    "wide": (32, 180000),
    "sensor": (48, 190000),
    "heavy": (48, 190000),
}
METHODS = {
    "base": "Trajectory",
    "ppo": "PPO",
    "sac": "SAC",
    "cem": "CEM",
    "sacsmall": "SAC × 0.35",
}


def audit():
    result = {}
    for name in METHODS:
        seeds = [11] if name == "base" else [11, 22, 33]
        summary = {}
        for group, (n, first) in GROUPS.items():
            counts = []
            for seed in seeds:
                tag = f"{name}_{seed}"
                records = json.loads((OUT / f"{tag}_{group}.json").read_text())
                assert [v["sample"] for v in records] == list(range(first, first + n))
                counts.append(sum(v["ok"] for v in records))
                for v in records:
                    if v["ok"]:
                        assert (
                            v["clear"]
                            and not v["other"]
                            and v["alternate"]
                            and min(v["swaps"]) >= 15
                        )
                        assert (
                            v["min_pairs"] >= 2
                            and v["low_mm"] > 2
                            and 360 <= v["spin"] <= 370
                            and v["back"] < 1
                        )
                        assert (
                            v["slip"] < 0.003
                            and v["speed"] < 0.1
                            and min(v["positive_mJ"]) > 0.05
                            and v["peak"] < 6
                        )
                if group == "main":
                    with np.load(OUT / f"{tag}.npz") as f:
                        x = f["x"]
                        assert np.isfinite(x).all()
                        measured = score(x)
                        for k, v in measured.items():
                            np.testing.assert_allclose(records[0][k], v, atol=1e-8)
            summary[group] = {
                "success": sum(counts),
                "n": n * len(seeds),
                "by_seed": counts,
            }
        result[name] = summary
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    for k, g in audit().items():
        print(k, [v["by_seed"] for v in g.values()])
