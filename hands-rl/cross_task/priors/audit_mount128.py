"""Choose using historical approach feasibility alone. Test full outcomes on new resets."""

import csv
import json
from itertools import permutations
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
shapes = ("round", "fillet90", "oval", "fillet65")
sizes = (26, 28, 30)
mount = {26: 14, 28: 23, 30: 21}


def safe(a):
    t, back, other, peak, pair = a[:5]
    assert 0 <= t < 300 and min(back, other, peak, pair) >= 0
    return int(t > 0 and not back and not other and peak < 6 and pair > 0.001)


old = json.loads((G / "prefix127.json").read_text())
train = {}
for block in old:
    for (d, k, i, j, p), *v in block:
        key = d, k, i, j, p
        assert key not in train
        train[key] = safe(v)
assert len(train) == 1080
cases = json.loads((G / "mount128.json").read_text())
assert [c for c, _ in cases] == [
    [d, k, i, j] for d in sizes for k in shapes for i in range(8) for j in range(6)
]
ys = []
prefix = []
decisions = []
score_grid = []
for (d, k, i, j), arms in cases:
    poses = [mount[d], 0, 1]
    assert [p for p, *_ in arms] == poses
    labels = [safe(a) for _, a, _ in arms]
    prefix.append(labels)
    for flag, (_, _, v) in zip(labels, arms):
        assert len(v) == 4
        for ok, n, spin, peak, pairs, steps in v:
            assert ok in (0, 1) and 1 <= n <= 20 and np.isfinite([spin, peak]).all()
            assert not ok or (
                flag
                and n == 20
                and steps == 4060
                and peak < 6
                and pairs >= 2
                and 360 <= spin <= 370
            )
    ys.append([[a[0] for a in v] for _, _, v in arms])
    hist = np.array(
        [[[train[d, k, h, m, p] for h in range(5)] for m in range(6)] for p in poses]
    ).sum(2)
    # Tie order: original mount, zero, one. Read only discretized material.
    score_grid.append(
        [hist.sum(1), hist[:, j], hist.reshape(3, 2, 3)[:, j // 3].sum(1)]
    )
    noise = np.random.default_rng(128900000 + 100 * d + i).normal(size=2)
    est = int((1.0 + 0.2 * (j // 3) + 0.05 * noise[0]) >= 1.1) * 3 + int(
        np.clip(np.rint(j % 3 + 0.5 * noise[1]), 0, 2)
    )
    decisions.append(
        [
            0,
            1,
            2,
            hist.sum(1).argmax(),
            hist[:, j].argmax(),
            hist[:, est].argmax(),
            hist[:, (j + 3) % 6].argmax(),
            hist.reshape(3, 2, 3)[:, j // 3].sum(1).argmax(),
        ]
    )
y = np.array(ys)
p = np.array(prefix)
u = np.array(decisions)
ix = np.arange(len(u))[:, None]
out = y[ix, u]
pre = p[ix, u]
assert not np.any(out > pre[:, :, None])
rng = np.random.default_rng(128)
w = rng.multinomial(8, [0.125] * 8, (30000, 3)) / 8
s = rng.multinomial(4, [0.25] * 4, 30000) / 4


def interval(a):
    x = a.reshape(3, 4, 8, 6, -1).mean((1, 3))
    draws = (
        np.einsum(
            "din,bdi,bn->b",
            x,
            w,
            s if x.shape[2] == 4 else np.ones((len(w), 1)),
            optimize=True,
        )
        / 3
    )
    return np.round([a.mean() * 100, *np.percentile(draws * 100, [2.5, 97.5])], 4)


def save(name, rows):
    with (D / name).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


names = ["original", "zero", "one", "blind", "exact", "noisy", "flip_mu", "mu_only"]
rows = [
    [
        "rule",
        "switch",
        "safe",
        "success",
        "safe_pp",
        "safe_lo",
        "safe_hi",
        "ok_pp",
        "lo",
        "hi",
        "wins",
        "losses",
        "changed_vs_blind",
        "vs_blind_pp",
        "blind_lo",
        "blind_hi",
    ]
]
groups = [["rule", "shape", "mu", "prefix_pass", "success"]]
for n, name in enumerate(names):
    diff = out[:, n] - out[:, 0]
    rows.append(
        [
            name,
            (u[:, n] != 0).sum(),
            pre[:, n].sum(),
            out[:, n].sum(),
            *interval(pre[:, n] - pre[:, 0]),
            *interval(diff),
            (diff > 0).sum(),
            (diff < 0).sum(),
            (u[:, n] != u[:, 3]).sum(),
            *interval(out[:, n] - out[:, 3]),
        ]
    )
    for k in shapes:
        for m in (0, 1):
            idx = [h for h, (c, _) in enumerate(cases) if c[1] == k and c[3] // 3 == m]
            groups.append([name, k, 1 + 0.2 * m, pre[idx, n].sum(), out[idx, n].sum()])
save("mount128.csv", rows)
save("profiles128.csv", groups)
print("oracle", p.max(1).sum(), y.max(1).sum())
print("success by policy", out.sum(0))
print(
    "opposing changes",
    [
        (int((pre[:, n] > pre[:, 0]).sum()), int((pre[:, n] < pre[:, 0]).sum()))
        for n in range(8)
    ],
)


# Keep the tie-breaking convention shared by all measurement arms.
a = np.array(score_grid)
ties = a == a.max(2, keepdims=True)
print("ties", (ties.sum(2) > 1).sum(0))
t = [
    [
        "tie_order",
        "blind",
        "exact",
        "mu_only",
        "delta_pp",
        "lo",
        "hi",
        "changed_choices",
    ]
]
for order in permutations(range(3)):
    u2 = np.array(order)[a[:, :, order].argmax(2)]
    w2 = y[ix, u2]
    if order == (0, 1, 2):
        assert np.array_equal(w2, out[:, [3, 4, 7]])
    t.append(
        [
            "-".join(map(str, order)),
            *w2.sum((0, 2)),
            *interval(w2[:, 1] - w2[:, 0]),
            int((u2[:, 1] != u2[:, 0]).sum()),
        ]
    )

save("ties128.csv", t)
eq = np.einsum("nka,nas->nks", ties / ties.sum(2, keepdims=True), y)
print("uniform tie successes", eq.sum((0, 2)), interval(eq[:, 1] - eq[:, 0]))
for d in sizes:
    idx = [n for n, (key, _) in enumerate(cases) if key[0] == d]
    print("diam", d, "exact minus blind", (out[idx, 4] - out[idx, 3]).sum())
