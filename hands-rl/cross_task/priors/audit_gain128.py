"""Match each gain perturbation to its archived 1 ms control."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def load(name):
    return json.loads(
        gzip.decompress((D / "../../handoff" / (name + ".json.gz")).read_bytes())
    )


a, b = load("rate127"), load("gain128")
assert len(a) == len(b) == 8 and len({c[2] for c, _ in b}) == 8
rows = [
    [
        "seed",
        "shape",
        "mu",
        "scale",
        "steps",
        "lift",
        "spin",
        "sample_peak",
        "native_peak",
        "gap_ms",
        "unsafe",
        "min_swaps",
        "alternating",
        "min_positive_mJ",
        "ok",
        "archived_alternate",
    ]
]
for (c, ref), (d, new) in zip(a, b):
    assert c == d and len(new) == 1
    for scale, (sub, hold, r, forces) in [(1, ref[2]), (0.5, new[0])]:
        assert sub == 2 and hold == 1 and c == r["case"]
        f = np.array(forces)
        assert np.isfinite(f).all() and f.shape == (2 * r["steps"], 3)
        t = r["launch"]
        assert np.isclose(f[1::2].max(), r["peak"])
        g = (f[2 * t + 1 :] > 0.001).sum(1)
        assert g[::2].min() == r["min_pairs"]
        unsafe = int(g.min() < 2 or f.max() >= 6)
        rows.append(
            [
                c[2],
                c[-1],
                1.2 if c[1] == 0 else 1,
                scale,
                r["steps"],
                t,
                r["spin"],
                r["peak"],
                f.max(),
                (g < 2).sum(),
                unsafe,
                min(r["swaps"]),
                int(r["alternate"] and sum(r["swaps"]) >= 3),
                min(r["positive_mJ"]),
                int(r["ok"]),
                int(r["alternate"]),
            ]
        )
with (D / "gain128.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
for scale in (1, 0.5):
    z = np.array([r[4:] for r in rows[1:] if r[3] == scale])
    print(
        scale,
        "full lift max_spin peak gap_ms unsafe swaps alt work ok",
        (z[:, 0] == 4060).sum(),
        (z[:, 1] > 0).sum(),
        z[:, 2].max(),
        z[:, 4].max(),
        z[:, 5].sum(),
        z[:, 6].sum(),
        z[:, 7],
        z[:, 8].sum(),
        (z[:, 9] > 0.05).sum(),
        z[:, 10].sum(),
    )
