"""Audit paired timing, channel switches and strict failures during approach."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
profiles = ("round", "fillet90", "oval", "fillet65")
dims = (26, 28, 30)
arms = ("hold", "early", "network", "feedback", "late", "noise")
keys = [
    (d, k, i, j) for d in dims for k in profiles for i in range(5) for j in range(6)
]
data = json.loads((G / "early127.json").read_text())
assert [tuple(k) for k, *_ in data] == [
    (s, *key) for s in (33, 55, 77, 99) for key in keys
]
for (_, d, _, i, j), noise, r in data:
    expected = np.clip(
        2
        + 0.5 * (j % 3)
        + np.random.default_rng(127000000 + 100 * d + i).normal(0, 0.25),
        2,
        3,
    )
    assert noise == expected and len(r) == 6
    assert all(
        y in (0, 1) and 1 <= t <= 20 and 0 <= g <= t and np.isfinite(a)
        for y, t, g, a in r
    )
    if j % 3 == 2:
        assert all(a == r[0] for a in r[:5])
    if r[0][1] <= 4:
        assert r[0] == r[4]
z = np.array([v for _, _, v in data]).reshape(4, 3, 4, 5, 2, 3, 6, 4)
h = z[..., 0]
assert np.all(z[..., 1][h == 1] == 20)
prefix = json.loads((G / "prefix127.json").read_text())
assert len(prefix) == 12
by = {}
for block, (d, k) in zip(prefix, [(d, k) for d in dims for k in profiles]):
    chosen = block[0][0][-1]
    poses = list(dict.fromkeys((chosen, 0, 1)))
    assert [a[0] for a in block] == [
        [d, k, i, j, p] for p in poses for i in range(5) for j in range(6)
    ]
    for (d, k, i, j, p), start, back, other, peak, second, tip in block:
        assert 0 <= start < 300 and min(back, other, peak, second, *tip) >= 0
        for name, pose in (("chosen", chosen), ("zero", 0), ("one", 1)):
            if p == pose:
                by[d, k, i, j, name] = [
                    not start,
                    back > 0,
                    other > 0,
                    peak >= 6,
                    second <= 0.001,
                    sum(t > 0.001 for t in tip) < 2,
                ]
mask = np.array([any(by[(*key, "chosen")][:5]) for key in keys])
assert not h.reshape(4, -1, 6)[:, mask].any()


def save(tag, rows):
    with (D / (tag + ".csv")).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


p = [
    [
        "shape",
        "pose",
        "cases",
        "any_irreversible",
        "never_lifted",
        "returned",
        "other",
        "overload",
        "lost_pair",
        "last_pair_missing",
    ]
]
for k in profiles:
    for name in ("chosen", "zero", "one"):
        a = np.array([by[(*key, name)] for key in keys if key[1] == k])
        p.append([k, name, len(a), a[:, :5].any(1).sum(), *a.sum(0)])
        print(p[-1])
save("prefix127", p)
rng = np.random.default_rng(127)
w = rng.multinomial(5, [0.2] * 5, (25000, 3)) / 5
s = rng.multinomial(4, [0.25] * 4, 25000) / 4


def ci(x):
    a = x.mean((2, 4, 5))
    t = np.einsum("ns,sdi,ndi->n", s, a, w, optimize=True)
    return np.round([100 * x.mean(), *np.percentile(t * 100, [2.5, 97.5])], 5)


rows = [
    ["contrast", "delta_pp", "lo", "hi", "wins", "losses", "s33", "s55", "s77", "s99"]
]
for label, x in [
    *((arm, h[..., i] - h[..., 0]) for i, arm in enumerate(arms[1:], 1)),
    ("early-late", h[..., 1] - h[..., 4]),
    ("interaction", h[..., 1] - h[..., 2] - h[..., 3] + h[..., 0]),
]:
    rows.append(
        [
            label,
            *ci(x),
            int((x > 0).sum()),
            int((x < 0).sum()),
            *x.sum((1, 2, 3, 4, 5)).astype(int),
        ]
    )
    print(rows[-1])
save("contrast127", rows)
rows = [["profile", "mu", "rho_mm", "cases", "late_eligible", *arms]]
for i, k in enumerate(profiles):
    for j, m in enumerate((1.0, 1.2)):
        for r, rho in enumerate((2.0, 2.5, 3.0)):
            a = z[:, :, i, :, j, r].reshape(-1, 6, 4)
            rows.append(
                [
                    k,
                    m,
                    rho,
                    len(a),
                    (a[:, 0, 1] > 4).sum(),
                    *a[:, :, 0].sum(0).astype(int),
                ]
            )
save("early127", rows)
print("success by shape", h.sum((0, 1, 3, 4, 5)))
print("mu", h.sum((0, 1, 2, 3, 5)), "rho", h.sum((0, 1, 2, 3, 4)))

# Collapse shared prefixes rather than counting them once per policy and arm.
rows = [
    [
        "profile",
        "mu",
        "prefixes",
        "chosen_bad",
        "all_mounts_bad",
        "bad_without_final_alarm",
        "late_calls",
        "any_arm_success",
    ]
]
for i, k in enumerate(profiles):
    for j, m in enumerate((1.0, 1.2)):
        selected = [key for key in keys if key[1] == k and key[3] // 3 == j]
        flags = np.array(
            [
                [by[(*key, name)] for name in ("chosen", "zero", "one")]
                for key in selected
            ]
        )
        bad = flags[:, :, :5].any(2)
        a = z[:, :, i, :, j].reshape(-1, 6, 4)
        rows.append(
            [
                k,
                m,
                len(selected),
                bad[:, 0].sum(),
                bad.all(1).sum(),
                (bad[:, 0] & ~flags[:, 0, 5]).sum(),
                (a[:, 0, 1] > 4).sum(),
                int(a[:, :, 0].max(1).sum()),
            ]
        )
save("opportunity127", rows)
for j, m in enumerate((1.0, 1.2)):
    print(m, np.array([r[2:] for r in rows[1:] if r[1] == m]).sum(0))
print(
    "any success",
    int(h.max(-1).sum()),
    "late read count",
    int((z[..., 0, 1] > 4).sum()),
)
print("conditional early - hold", ci((h[..., 1] - h[..., 0])[:, :, :2, :, 1:, :]))
