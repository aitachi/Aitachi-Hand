"""Complete the reset-panel by frozen-policy crossing. Keep the original arms intact."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def read(name):
    return json.loads((D / "../../geometry" / f"{name}.json").read_text())


old, new, bridge = map(read, ["factor137", "window138", "bridge138"])
assert len(old) == len(new) == 240 and len(bridge) == 480
y = np.empty((2, 240, 6, 2))
n = 0
for b in range(2):
    for j, (key, prior, measured, out) in enumerate(bridge[b * 240 : (b + 1) * 240]):
        orig = (old, new)[b][j]
        assert [key[:-1], prior, measured] == orig[:3] and key[-1] == 137 + b
        assert len(out) == (2, 4)[b]
        for count, z in out:
            n += count
            assert count == (1 if j % 4 == 3 else 2)
            assert len(z) == 2 and np.isfinite(z).all()
            if count == 1:
                assert z[0] == z[1]
            for ok, t, steps, spin, peak, pairs in z:
                assert ok in (0, 1) and 1 <= t <= 20
                assert not ok or (
                    steps == 4060
                    and t == 20
                    and 360 <= spin <= 370
                    and peak < 6
                    and pairs >= 2
                )
        a = [[z[0][0], z[(1, 3)[b]][0]] for _, z in orig[-1]]
        c = [[z[0][0], z[1][0]] for _, z in out]
        y[b, j] = c + a if b else a + c

print("new bridge runs", n)
y = y.reshape(2, 3, 2, 5, 2, 4, 6, 2)
# panel, diameter, reset, friction, policy
delta = 100 * (y[..., 1] - y[..., 0]).mean((2, 5))
v = delta[:, :, :, 1] - delta[:, :, :, 0]
rng = np.random.default_rng(138)
w = rng.multinomial(5, [0.2] * 5, (30000, 2, 3)) / 5
# simultaneous over 6 policies x 2 panels, conditional on frozen weights
draw = np.einsum("nbdi,bdip->nbp", w, v, optimize=True) / 3
m = v.mean((1, 2))
q = np.percentile(abs(draw - m).max((1, 2)), 95)
print("band", q, "means", m)
with (D / "bridge138.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        ["panel", "policy", "mu11_pp", "mu12_pp", "interaction_pp", "lo", "hi"]
    )
    for b in range(2):
        for p, seed in enumerate([33, 55, 77, 99, 88, 110]):
            a = m[b, p]
            writer.writerow(
                [137 + b, seed, *delta[b, :, :, :, p].mean((0, 1)), a, a - q, a + q]
            )
        for g in [slice(4), slice(4, None), slice(None)]:
            print(b, g, delta[b, :, :, :, g].mean((0, 1, 3)), m[b, g].mean())
print(
    "pooled",
    delta.mean((0, 1, 2, 4)),
    v.mean(),
    np.percentile(draw.mean((1, 2)), [2.5, 97.5]),
)
for j in range(2):
    z = delta[:, :, :, j, :].mean(-1)
    samples = np.einsum("nbdi,bdi->n", w, z) / 6
    print(
        j,
        "pointwise 90",
        np.percentile(samples, [5, 95]),
        "95",
        np.percentile(samples, [2.5, 97.5]),
    )
print("panel difference", np.percentile((draw[:, 1] - draw[:, 0]).mean(1), [2.5, 97.5]))
print("leave diameter out", [np.delete(v, j, axis=1).mean() for j in range(3)])
nontrivial = 100 * (y[:, :, :, :, :, :3, :, 1] - y[:, :, :, :, :, :3, :, 0]).mean(
    (2, 5, 6)
)
assert np.allclose(nontrivial, delta.mean(-1) * 4 / 3)
print("exclude identical commands", nontrivial.mean((0, 1, 2)))
