"""Recompute strict and extended counts from stored, paired MuJoCo trials."""

import json
import statistics as stats
from pathlib import Path

D = Path(__file__).resolve().parent / "grip"


def load(p):
    return json.loads(p.read_text())


def summarize(rows, flag):
    good = [r for r in rows if r[flag]]
    for r in good:
        assert r["deg"] >= 360 and r["still"] >= 5 and r["contacts"] >= 5
        assert not r["drop"] and r["peak"] <= 2
    return dict(
        n=len(rows),
        hits=len(good),
        no_air=sum(r["air"] == 0 for r in good),
        median_sec=round(stats.median(r["steps"] * 0.02 for r in good), 3)
        if good
        else None,
        drop_by_end=sum(r["drop"] for r in rows),
        peak_mm=round(max(r["peak"] for r in rows), 4),
    )


def audit():
    out = {}
    for name, root, start in [("initial", D, 20000), ("strict", D / "strict", 30000)]:
        out[name] = {}
        for algo in ["prior", "ppo", "sac", "cem"]:
            rows = []
            per = []
            cost = []
            for seed in [0] if algo == "prior" else [11, 22, 33]:
                data = load(root / f"{algo}_{seed}.eval")
                assert [r["seed"] for r in data] == list(range(start, start + 100))
                assert all(
                    r["strict"] == (r["success"] and r["steps"] <= 150) for r in data
                )
                if algo != "prior":
                    record = load(root / f"{algo}_{seed}.train")
                    assert record["decisions"] == 4096
                    cost.append(record)
                per.append(sum(r["strict"] for r in data))
                rows.extend(data)
            out[name][algo] = dict(
                per_seed=per,
                three=summarize(rows, "strict"),
                six=summarize(rows, "success"),
                training=cost,
            )
    feedback = load(D / "feedback.eval")
    assert [r["seed"] for r in feedback] == list(range(40000, 40200))
    assert all(r["steps"] <= 150 for r in feedback)
    out["feedback"] = summarize(feedback, "success")
    original = load(D / "strict/cem_11.eval")
    for key, file in [("linux", "controls.json"), ("windows", "controls_windows.json")]:
        rows = load(D / "strict" / file)
        assert len(rows) == 600
        controls = {}
        for name in ("zero", "random", "legacy", "replay", "fine_dt", "jitter2"):
            data = [r for r in rows if r["case"] == name]
            assert [r["seed"] for r in data] == [r["seed"] for r in original]
            controls[name] = sum(r["ok"] for r in data)
            if name == "replay":
                controls["paired"] = sum(
                    a["ok"] == b["strict"] for a, b in zip(data, original)
                )
        out[key] = controls
    assert out["linux"]["paired"] == 100
    (D / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    for k, v in audit().items():
        if k in ("initial", "strict"):
            for a, r in v.items():
                print(k, a, r["per_seed"], r["three"], r["six"]["hits"])
        else:
            print(k, v)
