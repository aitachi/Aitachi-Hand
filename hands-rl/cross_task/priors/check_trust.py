"""Independent action-update and batch stress panels. Resample seeds and starts."""

import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def read(name):
    return json.loads((D / name).read_text())


systems = []
for name in ("linux", "windows"):
    data = read(f"fixture/batch_{name}.json")
    x = []
    for seed in (101, 202, 303):
        offset, *modes = data[str(seed)]
        assert np.array_equal(
            offset,
            np.random.default_rng(seed + 109000)
            .uniform(-0.36, 0.36, 128)
            .astype(np.float32),
        )
        x.append([r[:2] for r in modes])
    a = np.concatenate(x, axis=2)
    assert a.shape == (3, 2, 384)
    systems.append(a)
    print(name, a[:, 0].sum(1), "differences vs 128", np.sum(a != a[0], 2))
print("between systems", (systems[0] != systems[1]).sum(2))

rows = sorted(read("../../geometry/trust_0.json") + read("../../geometry/trust_1.json"))
assert len(rows) == len({tuple(k) for k, *r in rows}) == 432
for k, seq, v, n in rows:
    assert len(seq) == min(4, n[0]) and len(v) == 9
    assert n[0] > 4 or len(set(v)) == 1
x = np.array([v for k, seq, v, n in rows]).reshape(4, 3, 3, 3, 4, 9)
print(
    "eligible", sum(n[0] > 4 for k, seq, v, n in rows), "total", x.sum((0, 1, 2, 3, 4))
)
for axis in (1, 2, 4):
    print(axis, x.sum(tuple(i for i in range(5) if i != axis)))
rng = np.random.default_rng(109)
w = rng.multinomial(4, [0.25] * 4, 50000) / 4
v = rng.multinomial(3, [1 / 3] * 3, (50000, 3)) / 3
for j in range(1, 9):
    d = x[..., j] - x[..., 0]
    ds = d.mean((2, 4))
    draws = np.einsum("bs,sdi,bdi->b", w, ds, v, optimize=True) / 3
    print(
        j,
        int((d > 0).sum()),
        int((d < 0).sum()),
        round(d.mean() * 100, 3),
        np.percentile(draws * 100, [2.5, 97.5]).round(2),
    )
z = read("../../handoff/release.json")
assert len(z) == len({tuple(r[0][0]) for r in z}) == 36
for i in range(5):
    r = [t[i] for o, t in z if t[i][1] is not None]
    pre, post = [np.array([v[j] for v in r]) for j in [3, 4]]
    print(
        "engine",
        i,
        "ok",
        sum(o[i + 1]["ok"] for o, t in z),
        "events",
        len(r),
        "pos",
        (post[:, 0] > 0).sum(),
        "pre/post",
        np.median(pre[:, 0]) * 1e6,
        np.median(post[:, 0]) * 1e6,
        "angle",
        np.median(post[:, 2]),
    )
for i in range(1, 5):
    pair = np.array(
        [
            [t[0][4][0], t[i][4][0]]
            for o, t in z
            if t[0][1] is not None and t[i][1] is not None
        ]
    )
    print("paired", i, len(pair), np.median(pair, 0) * 1e6)

for i in range(1, 5):
    pair = np.array(
        [
            [t[0][4][0], t[i][4][0]]
            for _, t in z
            if t[i][1] is not None and t[i][2] == t[0][2]
        ]
    )
    print(
        "same finger",
        i,
        len(pair),
        np.median(pair, 0) * 1e6,
        (pair[:, 0] > pair[:, 1]).sum(),
    )
cross = sorted(
    read("../../geometry/crossed_0.json") + read("../../geometry/crossed_1.json")
)
assert len(cross) == len({tuple(r[0]) for r in cross}) == 1008
a = np.array([r[2] for r in cross]).reshape(7, 2, 3, 6, 4, 2)
print("replication by seed", a.sum((1, 2, 3, 4)))
print("replication by diameter", a.sum((0, 2, 3, 4)))
for label, q in [("all", a), ("newer", a[:4]), ("previous", a[3:])]:
    delta = q[..., 1] - q[..., 0]
    n = len(q)
    sw = rng.multinomial(n, [1 / n] * n, 50000) / n
    pw = rng.multinomial(6, [1 / 6] * 6, (50000, 2)) / 6
    draws = np.einsum("bs,sdi,bdi->b", sw, delta.mean((2, 4)), pw, optimize=True) * 50
    print(
        label,
        q.sum((0, 1, 2, 3, 4)),
        delta.mean() * 100,
        np.percentile(draws, [2.5, 97.5]),
        sum(delta.ravel() > 0),
        sum(delta.ravel() < 0),
    )
