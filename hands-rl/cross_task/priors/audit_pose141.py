"""Separate mount screening from frozen validation using paired prefixes."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"


def load(name):
    return json.loads((G / (name + ".json")).read_text())


_, (mean, std, beta), _ = load("identify")
w = np.random.default_rng(141).multinomial(8, [1 / 8] * 8, (30000, 2)) / 8


def ci(z):
    draws = np.einsum("di,ndi->n", z.mean((0, 2, 4, 5)), w) / 2
    return np.round(100 * np.array([z.mean(), *np.percentile(draws, [2.5, 97.5])]), 3)


rows = [
    [
        "panel",
        "mount",
        "arm",
        "success",
        "orders",
        "wins",
        "losses",
        "pp",
        "lo",
        "hi",
        "net_cost1pp",
        "seed1",
        "seed2",
        "mu11",
        "mu12",
        "d26",
        "d30",
    ]
]
for name, seeds, count in [("pose141", (33, 77), 3), ("verify141", (55, 110), 2)]:
    a = load(name)
    assert [k for k, _ in a] == [
        [s, d, k, i, j]
        for s in seeds
        for d in (26, 30)
        for k in ("round", "mild")
        for i in range(8)
        for j in (2, 3, 6, 7)
    ]
    data = []
    for (s, d, k, i, j), arms in a:
        assert [r[0] for r in arms] == (
            list(range(3)) if count == 3 else [{26: 14, 30: 21}[d], 1]
        )
        for p, x, e, b, r in arms:
            for z in (b, r):
                ok, t, guard, spin, peak, pairs, n = z
                assert np.isfinite(z).all() and ok in (0, 1) and 1 <= t <= 20
                assert not ok or (
                    n == 4060
                    and t == 20
                    and 360 <= spin <= 370
                    and peak < 6
                    and pairs >= 2
                )
            if e is None:
                assert b == r and b[1] <= 4
            else:
                assert (
                    len(x) == 4
                    and b[1] > 4
                    and abs(
                        e
                        - np.clip(
                            np.r_[1.0, (np.ravel(x) - mean) / std] @ beta, 2.0, 3.2
                        )
                    )
                    < 1e-10
                )
            data.append(
                [b[0], r[0], int(e is not None), int(e is not None and e < 2.5)]
            )
    y = np.array(data).reshape(2, 2, 2, 8, 2, 2, count, 4)
    if count == 3:
        old = [r[0][0] for key, _, _, r in load("gate140") if key[-1] in (2, 3, 6, 7)]
        assert len(old) == 256 and not any(old)
        ref = np.zeros_like(y[..., 0, 0])
    else:
        ref = y[..., 0, 0]
    for h in range(count):
        b, r, can, buy = np.moveaxis(y[..., h, :], -1, 0)
        q = np.divide(
            buy.sum((3, 4, 5)),
            can.sum((3, 4, 5)),
            out=np.zeros((2, 2, 2)),
            where=can.sum((3, 4, 5)) > 0,
        )
        random = b + q[..., None, None, None] * (r - b)
        for arm, z, n in [
            ("prior", b, 0),
            ("read", r, can.sum()),
            ("gate", b + buy * (r - b), buy.sum()),
            ("random", random, buy.sum()),
        ]:
            label = "original" if count == 2 and h == 0 else str(h)
            row = [
                name,
                label,
                arm,
                z.sum(),
                n,
                (z > ref).sum() if arm != "random" else "",
                (z < ref).sum() if arm != "random" else "",
                *ci(z - ref),
                100 * (z - ref).mean() - n / 256,
                *z.sum((1, 2, 3, 4, 5)),
                *z.sum((0, 1, 2, 3, 5)),
                *z.sum((0, 2, 3, 4, 5)),
            ]
            rows.append(row)
            if arm == "prior" or count == 2:
                print(*row)
        print(
            name,
            h,
            "read vs own",
            ci(r - b),
            "gate vs random",
            ci(b + buy * (r - b) - random),
        )
with (D / "pose141.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
