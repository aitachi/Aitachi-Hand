"""Calibrate on low load. Evaluate the same setting at higher load."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
r = json.loads((D / "../../handoff/sliding.json").read_text())
engines = ["bullet", "elliptic", "pyramidal", "elliptic_4", "elliptic_8"]
assert [tuple(v[:5]) for v in r] == list(
    product(
        engines,
        (0.6, 1.2),
        (0.2, 0.8),
        (0.005, 0.05, 0.2, 0.6),
        np.arange(8) * np.pi / 4,
    )
)
a = np.array([v[5:] for v in r]).reshape(5, 2, 2, 4, 8, 3)
normal, drag, lateral = np.moveaxis(a, -1, 0)
err = abs(normal / np.array([0.2, 0.8])[None, None, :, None, None] - 1)
print("failed 5% by engine/load", (err > 0.05).sum((1, 3, 4)), err.max((1, 3, 4)))
assert normal.min() > 0 and drag.min() > 0 and np.max(abs(lateral)) < 1e-8
ratio = drag / normal
loss = abs(ratio - ratio[:1]).mean((1, 3, 4))
print("solver MAE at 0.2/0.8 N", loss.round(5), "max load error", err.max())
print("chosen", engines[1 + loss[1:, 0].argmin()])
for i, name in enumerate(engines):
    print(name, ratio[i, 1, 1].mean(-1).round(4))
with (D / "sliding.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["engine", "mu", "load", "speed", "normal", "drag", "ratio"])
    for i in range(0, len(r), 8):
        z = np.array([x[5:] for x in r[i : i + 8]])
        w.writerow([*r[i][:4], *z.mean(0)[:2], np.mean(z[:, 1] / z[:, 0])])
