"""Independent recomputation of the tripod acceptance gates, grouped by initial displacement."""

from pathlib import Path
import numpy as np
import json

ROOT = Path(__file__).resolve().parent / "cap_flip"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def passes(r):
    return (
        r["on_stand"]
        and r["grasp"]
        and r["lift"]
        and r["height_mm"] > 70
        and r["flip"]
        and r["tilt"] <= 12
        and r["turn"] >= 360
        and r["stable_ms"] >= 100
        and not r["bad"]
        and r["peak_mm"] <= 2
        and min(r["low_N"]) >= 0.01
        and not any(r["gaps"])
    )


def audit(stand):
    filtered = stand=="filtered"
    screw = filtered or stand == "screw"
    folder = ROOT.parent / "thumb_screw" if screw else ROOT / stand
    if filtered:folder=folder/"filtered"
    weights=folder.parent if filtered or stand=="flat/tuned" else folder
    first = (
        68000 if filtered else 67000
        if screw
        else 65000
        if stand == "flat/tuned"
        else 63000
        if stand == "flat"
        else 61000
    )
    rng = np.random.default_rng(29)
    samples = rng.integers(100, size=(10000, 100))
    results = {}
    for noise in [1, 2, 3]:
        groups = {}
        for method in ["base", "blind", "openloop", "ppo", "sac", "cem"]:
            if screw and method in ("blind", "openloop"):
                continue
            rows = []
            for seed in [11, 22, 33] if method in ["ppo", "sac", "cem"] else [0]:
                if seed:
                    train = read(weights / f"{method}_{seed}.train")
                    assert train["episodes"] == 128 and train["frames"] == 19200
                    assert (
                        weights
                        / (
                            f"{method}_{seed}"
                            + (".json" if method == "cem" else ".zip")
                        )
                    ).exists()
                batch = read(folder / f"{method}_{seed}_{noise}.eval")
                assert [r["seed"] for r in batch] == list(range(first, first + 100))
                for r in batch:
                    if screw:
                        assert r["ok"] == (
                            r["turn"] >= 360
                            and abs(r["depth_mm"] - 1.5) <= 0.08
                            and r["pitch_error_mm"] < 0.08
                            and r["stable_ms"] >= 100
                            and not r["bad"]
                            and not any(r["gaps"])
                            and min(r["low_N"]) >= 0.01
                        )
                    else:
                        assert passes(r) == r["ok"]
                    assert np.allclose(
                        r["xy_mm"],
                        np.random.default_rng(r["seed"]).normal(size=(16 if filtered else 1,2)).mean(0)
                        * (0.12 if screw else 1.2)
                        * noise,
                    )
                rows += batch
            good = [r for r in rows if r["ok"]]
            hits = np.array([r["ok"] for r in rows]).reshape(-1, 100)
            avg = hits.mean(0)
            if method == "base":
                baseline = avg

            def ci(v):
                return (
                    np.percentile(v[samples].mean(1) * 100, [2.5, 97.5])
                    .round(2)
                    .tolist()
                )

            groups[method] = dict(
                n=len(rows),
                success=len(good),
                by_seed=hits.sum(1).tolist(),
                pct=round(100 * avg.mean(), 2),
                ci=ci(avg),
                vs_base_pp=ci(avg - baseline),
                lifted=None if screw else sum(r["lift"] for r in rows),
                flipped=None if screw else sum(r["flip"] for r in rows),
                three_loaded=sum(not any(r["gaps"]) for r in rows),
                stable=sum(r["stable_ms"] >= 100 for r in rows),
                median_turn=round(float(np.median([r["turn"] for r in good])), 3)
                if good
                else None,
            )
        results[str(noise)] = groups
    return results


if __name__ == "__main__":
    results = {s: audit(s) for s in ["post", "flat", "flat/tuned", "screw","filtered"]}
    (ROOT / "stats.json").write_text(json.dumps(results, indent=2))
    for s, d in results.items():
        for level, group in d.items():
            print(s, level, [r["success"] for r in group.values()])
