"""Audit paired transfer panel, CPU stress replay, independent simulator starts and identification."""

import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def read(name):
    return json.loads((D / name).read_text())


rows = sorted(
    read("../../geometry/external_0.json") + read("../../geometry/external_1.json")
)
assert len({tuple(k) for k, r in rows}) == len(rows) == 768
x = np.array([[v[0] for v in r] for k, r in rows]).reshape(4, 4, 3, 4, 4, 4)
print("external", x.sum((0, 1, 2, 3, 4)))
for i in range(5):
    print(i, x.sum(tuple(j for j in range(5) if i != j)))
diff = x[..., 3] - x[..., 2]
print("wins/losses", int((diff > 0).sum()), int((diff < 0).sum()))
# Keep each diameter fixed; resample its four positions, preserving shape and material.
rng = np.random.default_rng(106)
w = rng.multinomial(4, [0.25] * 4, 100000) / 4
v = rng.multinomial(4, [0.25] * 4, (100000, 4)) / 4
bs = np.einsum("ns,sdi,ndi->n", w, diff.mean((2, 4)), v, optimize=True) * 25
print("prior wait - nominal wait", 100 * diff.mean(), np.percentile(bs, [2.5, 97.5]))
a, b = [read("fixture/tilt_" + os + ".json") for os in ("linux", "windows")]
assert (
    set(a) == set(b) == {f"{s}_{q}" for s in [101, 202, 303] for q in [0.1, 0.2, 0.3]}
)
for q in [0.1, 0.2, 0.3]:
    u, y = [np.array([r[f"{s}_{q}"] for s in [101, 202, 303]]) for r in (a, b)]
    assert u.shape == y.shape == (3, 2, 128)
    print(q, u[:, 0].sum(), y[:, 0].sum(), (u != y).sum((0, 2)))
h = read("../../handoff/damping.json")
assert len(h) == len({tuple(r[0]) for r in h}) == 36
for i in range(1, 6):
    z = [r[i] for r in h]
    print(
        "contact",
        i,
        sum(r["ok"] for r in z),
        sum(r["min_pairs"] >= 2 and r["steps"] == 4060 for r in z),
        sum(r["peak"] >= 6 for r in z),
        np.median([r["spin"] for r in z]),
        np.median([r["slip"] for r in z]) * 1000,
    )
cal, (mean, std, beta), test = read("../../geometry/identify.json")
assert len(cal) == 96 and len(test) == 216
assert not ({k[0] for k, r in cal} & {k[0] for k, *r in test})
assert not ({k[-1] for k, r in cal} & {k[-1] for k, *r in test})
assert not ({k[3] for k, r in cal} & {k[3] for k, *r in test})
results = []
for key, hold, readout, estimate in test:
    seq, pred, ok, n = hold
    assert bool(pred) == (n > 4)
    if pred:
        z = (np.ravel(seq) - mean) / std
        np.testing.assert_allclose(np.clip(np.r_[1, z] @ beta, 2.0, 3.2), pred[0])
    else:
        assert hold[2:] == readout == estimate
    target = [2.05, 2.45, 2.95, 3.05][key[-1] - 4]
    buy = bool(pred) and abs(pred[0] - 3) > 0.25
    results.append(
        [
            ok,
            readout[0],
            estimate[0],
            readout[0] if buy else ok,
            buy,
            bool(pred),
            abs(pred[0] - target) if pred else 0,
            abs(3 - target) if pred else 0,
        ]
    )
z = np.asarray(results)
print("calibration", sum(r[-1] > 4 for k, r in cal))
print("identification", z.sum(0), "MAE", z[:, 6:].sum(0) / z[:, 5].sum())
rate = z[:, 4].sum() / z[:, 5].sum()
print("same-budget random expected", z[:, 0].sum() + rate * (z[:, 1] - z[:, 0]).sum())
for i in (0.0, 0.01, 0.05):
    print(
        "net",
        i,
        z[:, [0, 1, 2, 3]].mean(0)
        - i * np.array([0, z[:, 5].mean(), 0, z[:, 4].mean()]),
    )

live = [(np.ravel(v[0]), [2.,2.4,2.8,3.2][k[-1]]) for k,v in cal if v[-1]>4]
X,y=map(np.array,zip(*live))
np.testing.assert_allclose(X.mean(0),mean)
np.testing.assert_allclose(np.maximum(1e-5,X.std(0)),std)
A=np.column_stack((np.ones(len(X)),(X-mean)/std))
np.testing.assert_allclose(np.linalg.solve(A.T@A+np.diag([0.]+[10.]*40),A.T@y),beta,atol=1e-8)
print("training mean MAE", np.mean([abs([2.05,2.45,2.95,3.05][k[-1]-4]-y.mean()) for k,r,*rest in test if r[-1]>4]))
key="202_0.3"
l,wins=[read(f"fixture/repeat_{os}.json")[key] for os in ("linux","windows")]
assert l[2]==wins[2] and l[:2]==a[key] and wins[:2]==b[key]
print("confirmed",l[0][127],wins[0][127])
