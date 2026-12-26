"""Validate archived trials, grouped seeds, legacy pairs and all 22 raw traces."""

import json

import numpy as np

from bare import score
from roll_train import GROUPS, OUT

METHODS = ("fixed", "base", "ppo", "sac", "cem")
SEEDS = (11, 22, 33)


def read(tag):
    return json.loads((OUT / f"{tag}.json").read_text())


def valid(r):
    return all(
        (
            r["steps"] == 4060,
            r["clear"],
            not r["other"],
            r["low_mm"] > 2,
            r["upright"] > 0.97,
            360 <= r["spin"] <= 370,
            r["speed"] < 0.1,
            r["slip"] < 0.003,
            min(r["swaps"]) >= 19,
            r["alternate"],
            r["back"] < 1,
            r["progress"] > 0,
            min(r["positive_mJ"]) > 0.05,
            r["peak"] < 6,
            r["min_pairs"] >= 2,
        )
    )


def check(rows, group="sensor"):
    start, n, *_ = GROUPS[group]
    assert [r["sample"] for r in rows] == list(range(start, start + n))
    assert all(valid(r) == r["ok"] for r in rows)
    return sum(r["ok"] for r in rows)


def audit():
    output = {}
    for name in (*METHODS, "previous", "no_penalty"):
        seeds = (11,) if name in ("fixed", "base") else SEEDS
        result = {}
        for group in GROUPS if name in METHODS else ("sensor", "blind"):
            passed = []
            for seed in seeds:
                tag = f"{name}_{seed}_{group}"
                rows = read(tag)
                passed.append(check(rows, group))
                if name in METHODS and group in ("sensor", "blind"):
                    with np.load(OUT / f"{tag}.npz") as f:
                        x = f["x"]
                        assert x.shape == (rows[0]["steps"], 43)
                        assert np.isfinite(x).all()
                        assert f["actions"].shape == ((len(x) - 460) // 180, 3)
                        for k, v in score(x).items():
                            np.testing.assert_allclose(v, rows[0][k], atol=1e-8)
            result[group] = {
                "passed": sum(passed),
                "n": len(seeds) * GROUPS[group][1],
                "by_seed": passed,
            }
        output[name] = result
    output["ablate"] = {
        tag: check(read(tag)) for tag in ("mount", "pose_only", "gain", "feed", "brake")
    }
    output["platform"] = {
        os: [check(read(f"{os}_actor_{s}")) for s in SEEDS]
        for os in ("Linux", "Windows")
    }
    legacy = read("legacy")
    assert len(legacy) == 5
    for row in legacy:
        current = read(f"ppo_{row['seed']}_sensor")[row["sample"] - 190000]
        assert not row["original"]["ok"] and row["delta"] < 1e-7 and current["ok"]
    (OUT / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


if __name__ == "__main__":
    for k, v in audit().items():
        print(k, v)
