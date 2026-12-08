"""Aggregate the object-twirl comparison matrix (coin / stick).

Reads <root>/<task>_<algo>_s<k>/eval.json (plus episodes.csv for training
curves) and writes summary.json + a compact markdown table.

Usage: python scripts/aggregate_obj.py <results_root> [...more roots]
Each root may hold runs of one or both tasks; run dirs carry the task prefix.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_runs(roots):
    runs = []
    for root in roots:
        for d in sorted(Path(root).glob("*_*_s*")):
            meta = d / "eval.json"
            if not meta.is_file():
                continue
            name = d.name
            tag = "ext" if name.endswith("_ext") else ""
            if tag:
                name = name[: -len("_ext")]
            task, _, rest = name.partition("_")
            algo, _, seed = rest.rpartition("_s")
            if not algo or not seed.isdigit():
                continue
            runs.append({
                "task": task, "algo": algo, "seed": int(seed), "tag": tag,
                "eval": json.loads(meta.read_text(encoding="utf-8")),
                "episodes": str(d / "episodes.csv"),
            })
    return runs


def curve_score(episode_csv: str, last_frac=0.25):
    """Mean episode reward over the trailing slice of training."""
    rows = []
    with open(episode_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(float(r["reward"]))
    if not rows:
        return None
    k = max(1, int(len(rows) * last_frac))
    return float(np.mean(rows[-k:]))


def agg(runs):
    out = {}
    by = defaultdict(list)
    for r in runs:
        by[(r["task"], r["algo"] + ("_ext" if r.get("tag") else ""))].append(r)
    for (task, algo), rs in sorted(by.items()):
        succ = [r["eval"]["success_rate"] for r in rs]
        spin = [r["eval"].get("mean_abs_spin_deg") or 0.0 for r in rs]
        rew = [r["eval"]["mean_reward"] for r in rs]
        drop = [r["eval"].get("drop_rate") or 0.0 for r in rs]
        curves = [c for c in (curve_score(r["episodes"]) for r in rs) if c is not None]
        best = max(rs, key=lambda r: r["eval"].get("mean_abs_spin_deg") or 0)
        out[f"{task}:{algo}"] = {
            "n": len(rs),
            "success_mean": float(np.mean(succ)), "success_std": float(np.std(succ)),
            "success_best": float(np.max(succ)),
            "spin_deg_mean": float(np.mean(spin)), "spin_deg_std": float(np.std(spin)),
            "spin_deg_best": float(np.max(spin)),
            "reward_mean": float(np.mean(rew)), "reward_std": float(np.std(rew)),
            "drop_rate_mean": float(np.mean(drop)),
            "train_curve_reward_mean": float(np.mean(curves)) if curves else None,
            "best_seed": best["seed"],
        }
    return out


def table(summary, tasks=("coin", "stick")):
    lines = ["| task | algo | n | success | spin(deg) | reward | drop |",
             "|---|---|---|---|---|---|---|"]
    for key, s in summary.items():
        task, algo = key.split(":")
        lines.append(
            f"| {task} | {algo} | {s['n']} "
            f"| {s['success_mean']:.2f}±{s['success_std']:.2f} (best {s['success_best']:.2f}) "
            f"| {s['spin_deg_mean']:.1f}±{s['spin_deg_std']:.1f} (best {s['spin_deg_best']:.1f}) "
            f"| {s['reward_mean']:.2f}±{s['reward_std']:.2f} "
            f"| {s['drop_rate_mean']:.2f} |")
    return "\n".join(lines)


def main():
    roots = sys.argv[1:]
    runs = load_runs(roots)
    summary = agg(runs)
    out_path = Path(roots[0]).parent / "objects_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(table(summary))
    print(f"\n[{len(runs)} runs] -> {out_path}")


if __name__ == "__main__":
    main()
