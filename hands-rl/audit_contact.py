"""Audit both experiments from archived per-episode data, including clustered uncertainty."""

from strict_four import OUT
import numpy as np
import json


def read(p):
    return json.loads(p.read_text())


def stats(directory, first):
    rng = np.random.default_rng(909)
    boot = rng.integers(100, size=(10000, 100))
    groups = {}
    for name in ["old", "unbraked", "prior", "ppo", "sac", "cem"]:
        if first == 43000 and name == "unbraked":
            continue
        seeds = (11, 22, 33) if name in ("ppo", "sac", "cem") else (0,)
        rows = []
        training = []
        for seed in seeds:
            path = directory / f"{name}_{seed}"
            records = read(path.with_suffix(".stress" if first == 45000 else ".eval"))
            assert [r["seed"] for r in records] == list(range(first, first + 100))
            if seed:
                t = read(path.with_suffix(".train"))
                assert t["history"][-1]["decisions"] == 4096
                assert (
                    t["stage"]
                    == max(
                        range(4),
                        key=lambda i: (
                            t["history"][i]["dev"],
                            t["history"][i]["progress"],
                        ),
                    )
                    + 1
                )
                assert path.parent.joinpath(
                    path.name
                    + "_"
                    + str(t["stage"])
                    + (".json" if name == "cem" else ".zip")
                ).exists()
                training.append(t["history"][-1])
            for r in records:
                assert 0 < r["steps"] <= 150
                assert r["fingers"] == (
                    min(r["push"]) >= 5
                    and min(r["cycles"]) >= 3
                    and min(r["work_uJ"]) > 1
                )
                assert r["settled"] == (r["still"] >= 5 and r["deg"] >= 360)
                assert r["ok"] == (
                    r["settled"]
                    and r["fingers"]
                    and r["lost"] == r["air"] == 0
                    and r["peak_mm"] <= 2
                )
                assert (r["min_N"] >= 0.001) == (r["lost"] == 0)
                assert all(p <= h for p, h in zip(r["push"], r["hit"]))
            rows += records
        wins = np.array([r["ok"] for r in rows]).reshape(-1, 100)
        if name == "old":
            baseline = wins.mean(0)
        if name == "prior":
            prior = wins.mean(0)

        def ci(arr):
            return np.round(
                np.percentile(arr[boot].mean(axis=1) * 100, [2.5, 97.5]), 2
            ).tolist()

        def count(k):
            return sum(bool(r[k]) for r in rows)

        good = [r for r in rows if r["ok"]]
        times = np.array([r["steps"] * 0.02 for r in good])
        groups[name] = dict(
            n=len(rows),
            success=len(good),
            by_seed=wins.sum(1).tolist(),
            pct=round(100 * wins.mean(), 2),
            ci=ci(wins.mean(0)),
            gain_vs_old_ci=ci(wins.mean(0) - baseline),
            gain_vs_prior_ci=ci(wins.mean(0) - prior) if len(seeds) > 1 else None,
            fingers=count("fingers"),
            settled=count("settled"),
            continuous=sum(not r["lost"] and not r["air"] for r in rows),
            missed_by_20ms=sum(not r["air"] and r["lost"] > 0 for r in rows),
            penetration_fail=sum(r["peak_mm"] > 2 for r in rows),
            p50_p95_s=np.round(
                np.quantile(times, [0.5, 0.95], method="higher"), 3
            ).tolist(),
            mean_push=np.round(np.mean([r["push"] for r in good], axis=0), 2).tolist(),
            median_min_mN=round(np.median([r["min_N"] for r in good]) * 1000, 3),
            training_frames=sum(t["frames"] for t in training),
            train_seconds=round(sum(t["seconds"] for t in training), 2),
        )
    return groups


if __name__ == "__main__":
    d = dict(
        first=stats(OUT, 43000),
        final=stats(OUT / "final", 44000),
        stress=stats(OUT / "final", 45000),
    )
    (OUT / "summary.json").write_text(json.dumps(d, indent=2))
    for k, v in d.items():
        for a, r in v.items():
            print(
                k, a, r["by_seed"], r["continuous"], r["settled"], r["gain_vs_prior_ci"]
            )
