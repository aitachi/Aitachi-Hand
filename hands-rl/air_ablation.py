"""Counterfactual replay: freeze a single finger at its initial joint targets."""

import json

import numpy as np

from air_turn import OUT, Engine


def ablate():
    e = Engine()
    with np.load(OUT / "ppo_11.npz") as file:
        actions = file["actions"]
    result = {}
    for name, indices in [
        ("thumb", slice(0, 4)),
        ("index", slice(4, 7)),
        ("middle", slice(7, 10)),
        ("all", slice(0, 10)),
    ]:
        m = e.m
        ids = e.a[indices]
        limits = m.actuator_ctrlrange[ids].copy()
        q = e.pre[0, indices]
        m.actuator_ctrlrange[ids] = np.column_stack((q - 1e-8, q + 1e-8))
        assert m.actuator_ctrllimited[ids].all()
        e.reset(170000)
        for act in actions:
            _, _, done = e.step(act)
            if done:
                break
        result[name] = e.result
        assert not e.result["ok"]
        m.actuator_ctrlrange[ids] = limits
    return result


if __name__ == "__main__":
    rows = ablate()
    (OUT / "ablation.json").write_text(json.dumps(rows, indent=2) + "\n")
    for k, r in rows.items():
        print(k, r["spin"], r["clear"], r["swaps"])
