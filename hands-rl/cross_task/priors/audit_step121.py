"""At fixed elapsed time check vertical impulse and sensitivity to the integration step."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
H = D / "../../handoff"
prev = [r for r in json.loads((H / "transient.json").read_text()) if r[4] == np.pi / 8]
for tag in ("step121", "cadence121", "fine122"):
    print(tag)
    r = json.loads((H / f"{tag}.json").read_text())
    fine = tag == "fine122"
    if fine:
        assert [tuple(row[:6]) for row in r] == list(
            product(
                ("bullet", "elliptic_20_1", "elliptic_4_2"),
                (0.5, 1.0, 1.25),
                (0.12, 0.25, 0.6),
                (0.015, 0.12, 0.4, 0.8),
                (np.pi / 7,),
                (1, 4, 8),
            )
        )
    else:
        assert len(r) == 432 and [row[:6] for row in r] == [
            [*b[:5], sc] for b in prev for sc in (1, 2, 4)
        ]
        for a, b in zip(r[::3], prev):
            assert np.allclose(
                np.array(a[6])[:, :2], np.array(b[5])[:, :2], atol=1e-12, rtol=0
            )
    y = np.array([row[6] for row in r]).reshape(-1, 36, 3, 6, 7)
    assert np.isfinite(y).all()
    normal, drag, v0, v1, off, peak, vmax = np.moveaxis(y, -1, 0)
    load = np.array([row[2] for row in r[:108:3]])[:, None, None]
    assert np.allclose(normal - load, 0.02 * (v1 - v0) / 0.08, atol=1e-10, rtol=0)
    assert np.allclose(v0[..., 1:], v1[..., :-1])
    err = abs(normal / load - 1)
    assert normal.min() >= 0 and np.all(off[normal <= 1e-8] == 1)
    ratio = np.divide(
        drag, normal, out=np.full_like(normal, np.nan), where=normal > 1e-8
    )
    rows = [
        [
            "engine",
            "step_ms",
            "failed_any_window",
            "worst_window_error",
            "max_off_fraction",
            "peak_over_load",
            "loaded_drag_ratio_mae",
            "unloaded_windows",
            "worst_480ms_error",
        ]
    ]
    for i, name in enumerate([x[0] for x in r[::108]]):
        for j, dt in enumerate([2, 0.5, 0.25] if fine else [2, 1, 0.5]):
            e = err[i, :, j]
            row = [
                name,
                dt,
                (e.max(1) > 0.05).sum(),
                e.max(),
                off[i, :, j].max(),
                (peak[i, :, j] / load[:, 0]).max(),
                np.nanmean(abs(ratio[i, :, j] - ratio[0, :, j])),
                int((normal[i, :, j] <= 1e-8).sum()),
                abs(normal[i, :, j].mean(1) / load[:, 0, 0] - 1).max(),
            ]
            print(name, np.round(row[1:], 4))
            rows.append(row)
    with (D / f"{tag}.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
