"""Physical shift diagnostics. Archived policies, paired starts, no pooled p-value."""

import json

import numpy as np
from analyze import D, write

shapes = ["round", "mild", "hex"]
raw = json.loads((D / "hand145b.json").read_text())
assert [k for k, _ in raw] == [
    [shape, w, i] for i in range(3) for shape in shapes for w in (0.8, 1.2)
]
rows = []
for key, z in raw:
    expected = [
        [s, mu, r / 1000, p]
        for s in range(11, 111, 11)
        for mu in (1.08, 1.2)
        for r in (2.35, 2.55, 2.75, 3.05)
        for p in (14, 0)
    ]
    assert [x[:4] for x in z] == expected
    for _, _, _, _, ok, steps, peak, pairs, spin in z:
        assert np.isfinite([peak, spin, pairs, steps]).all()
        assert ok in (0, 1) and (
            not ok or (steps == 4060 and peak < 6 and pairs >= 2 and 360 <= spin <= 370)
        )
    rows.append(z)
x = np.asarray(rows).reshape(3, 3, 2, 10, 2, 4, 2, 9)
r = []
for j, shape in enumerate(shapes):
    for q, w in enumerate((0.8, 1.2)):
        a = x[:, j, q]
        prior = a[..., 0, :]
        alt = a[..., 1, :]
        route = np.where(prior[..., 2:3] < 0.0026, prior, alt)
        for name, z in zip(["14", "0", "rule"], [prior, alt, route], strict=True):
            r.append(
                {
                    "shape": shape,
                    "mass_scale": w,
                    "arm": name,
                    "n": z[..., 4].size,
                    "successes": int(z[..., 4].sum()),
                    "over": int((z[..., 6] >= 6).sum()),
                    "gap": int((z[..., 7] < 2).sum()),
                    "peak_N": z[..., 6].max(),
                    "by_seed": " ".join(map(str, z[..., 4].sum((0, 2, 3)).astype(int))),
                }
            )
write("physical", r)
print(sum(z["successes"] for z in r if z["arm"] != "rule"), "raw successes")
