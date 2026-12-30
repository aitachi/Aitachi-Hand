from solver import t, trial, np, json, R
import sys

t.set_default_device("cuda")
c = json.load(open("lock.json"))["c"]
from solver import FIXED

c = FIXED | c
arms = {
    "adaptive": c,
    "fixed": FIXED,
    "matched": c | {"dynamic": 0, "diag": 0},
    "uniform": c | {"weight": 0},
    "scalar": c | {"diag": 0},
    "strong": FIXED | {"ridge": 0.05},
    "ridge": dict(type="base"),
}
for ff in [0, 3]:
    for ww in [0, 0.65]:
        for rr in [0.05, 0.35]:
            arms[f"f{ff}w{ww}r{rr}"] = dict(features=ff, weight=ww, ridge=rr)
# Pack independent seed streams by row, preserving method-major order.
import solver

seeds = list(map(int, sys.argv[1:]))
m = len(seeds)


def samples(seed):
    t.manual_seed(seed)
    task = t.arange(6, 9).repeat(3)
    x, v, k = solver.init(task, 128 * 96)
    noise = t.randn(9, 96, 32, 128)
    t.manual_seed(seed + 500000)
    a, b, f = solver.init(task, 1024)
    return [x, v, *k, noise, a, b, *f]


data = [
    t.stack(v, 1).flatten(0, 1) for v in zip(*[samples(6970000 + i) for i in seeds])
]


def init(task, n):
    if n == 1024:
        return data[13], data[14], data[15:]
    row = [x.reshape(9 * m, 96, 128)[:, init.i] for x in data[:12]]
    init.i += 1
    return row[0], row[1], row[2:]


def random(x):
    j = random.j
    random.j += 1
    return data[12][:, j // 32, j % 32]


solver.init = init
t.randn_like = random
out = {}
for name, cfg in arms.items():
    init.i = random.j = 0
    row = trial(t.arange(6, 9).repeat(m), 0, cfg, epochs=96, width=128)
    if out:
        assert np.array_equal(row["h"][:, 0], out["adaptive_h"][:, 0])
    assert random.j == 96 * 32
    out.update({name + "_" + k: x for k, x in row.items()})
    print(name, row["seconds"], flush=True)
for j, i in enumerate(seeds):
    np.savez_compressed(
        R / f"confirm{i}.npz",
        **{
            k: (
                v / m
                if k.endswith("seconds")
                else v.reshape(-1, m, 3, *v.shape[1:])[:, j].reshape(-1, *v.shape[1:])
            )
            for k, v in out.items()
        },
    )
