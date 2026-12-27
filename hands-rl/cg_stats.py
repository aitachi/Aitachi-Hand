"""Reconstruct paired cells and cross seed and diameter bootstrap weights."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "geometry"
SEEDS = list(range(11, 111, 11))
DIAM = (26, 28, 30, 25, 27, 29, 31)


def read(key):
    return json.loads((ROOT / f"{key}.json").read_text())


def write(key, x):
    (ROOT / f"{key}.json").write_text(json.dumps(x, indent=2) + "\n")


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


def collect():
    specs = {
        "linux_test": {
            "fixed": 1,
            "prior": 1,
            "ik": 1,
            "servo": 1,
            "joint": 10,
            "sequential": 5,
            "raw": 5,
            "freeze": 5,
            "dynamic": 5,
            "phase": 5,
            "reward": 5,
            "sac": 5,
            "cem": 5,
        },
        "peer_test": {"joint": 10},
        "windows_test": {"joint": 4, "ik": 1},
        "extra_test": {"retrieve": 10, "replay": 5, "ik": 1, "servo": 1},
        "extra_confirm": {
            "track": 10,
            "shield": 5,
            "ik": 1,
            "servo": 1,
            "replay": 10,
            "retrieve": 10,
        },
        "windows_confirm": {"track": 4},
        "stress": {
            "clean": 10,
            "sensor": 10,
            "mount": 10,
            "default": 10,
            "control": 1,
            "control_default": 1,
        },
    }
    data = {}
    mat = {}
    count = 0
    for split, methods in specs.items():
        base = 830000 if split == "stress" else 720000 if "confirm" in split else 610000
        expected = [
            [d, j, base + d * 100 + j * 10 + i]
            for d in DIAM
            for j in range(5)
            for i in range(3)
        ]
        for m, n in methods.items():
            key = f"{split}_{m}"
            A = []
            for s in SEEDS[:n]:
                rows = read(f"{key}_{s}")
                assert [r["case"] for r in rows] == expected, key
                assert all(r["ok"] == valid(r) for r in rows), key
                A.append([int(r["ok"]) for r in rows])
                count += len(rows)
            a = np.array(A).reshape(n, 7, 5, 3)
            mat[key] = a
            data[key] = {
                "passed": int(a.sum()),
                "n": int(a.size),
                "held": int(a[:, 3:].sum()),
                "by_seed": a.sum((1, 2, 3)).tolist(),
                "by_object": a.sum((0, 2, 3)).tolist(),
                "by_friction": a.sum((0, 1, 3)).tolist(),
                "grid": a.sum((0, 3)).tolist(),
            }
    pairs = {}
    for label, a, b, n in [
        ("alternate", "linux_test_joint", "linux_test_sequential", 5),
        ("vs_raw", "linux_test_joint", "linux_test_raw", 5),
        ("terminal", "linux_test_joint", "linux_test_reward", 5),
        ("vs_servo", "linux_test_joint", "linux_test_servo", 10),
        ("reroute", "extra_test_retrieve", "linux_test_joint", 10),
        ("repeat_route", "extra_confirm_retrieve", "extra_confirm_replay", 10),
        ("track", "extra_confirm_track", "extra_confirm_retrieve", 10),
        ("limit", "extra_confirm_shield", "extra_confirm_track", 5),
        ("actor", "stress_clean", "stress_control", 10),
        ("friction_hint", "stress_clean", "stress_default", 10),
        ("unknown_actor", "stress_default", "stress_control_default", 10),
        ("allocation", "stress_sensor", "stress_mount", 10),
        ("pose_info", "stress_clean", "stress_mount", 10),
        ("policy_info", "stress_clean", "stress_sensor", 10),
        ("peer", "peer_test_joint", "linux_test_joint", 10),
        ("platform", "windows_test_joint", "linux_test_joint", 4),
        ("platform_track", "windows_confirm_track", "extra_confirm_track", 4),
    ]:
        d = mat[a][:n] - mat[b][:n]
        pairs[label] = {
            "a": a,
            "b": b,
            "win": int((d > 0).sum()),
            "loss": int((d < 0).sum()),
            "n": int(d.size),
            "cells": d.mean((2, 3)).tolist(),
        }
    assert np.array_equal(mat["linux_test_joint"][:5], mat["extra_test_replay"])
    write("summary", {"total": count, "results": data})
    write("paired", pairs)
    print(count)


def bootstrap():
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(811)
    res = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "replicates": 50000,
    }
    for name, p in read("paired").items():
        v = torch.tensor(p["cells"], device=device, dtype=torch.float64)
        n, h = v.shape
        s = torch.randint(n, (50000, n, 1), device=device)
        j = torch.randint(h, (50000, 1, h), device=device)
        y = v[s, j].mean((1, 2)).cpu().numpy() * 100
        res[name] = [float(v.mean() * 100), *np.quantile(y, [0.025, 0.975]).tolist()]
    write("intervals", res)
    print(res)


if __name__ == "__main__":
    if "bootstrap" in sys.argv:
        bootstrap()
    else:
        collect()
