"""Follow-up controls, separate runtime replicas and native PPO transfer."""

import functools
import gzip
import itertools
import json
import operator
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def load(file):
    return json.loads(gzip.decompress((D / (file + ".json.gz")).read_bytes()))


main = load("episodes")
for m in ("sac", "sac_tr", "td3"):

    def select(items, m=m):
        return np.array(
            [x[4][0]["ok"] for x in sorted(items) if x[0] == "hopper" and x[1] == m]
        )

    local = select(load("local_gpu"))
    remote = select([x[1:] for x in main if x[0] == 16384])
    assert remote.shape == local.shape == (3, 9, 64)
    print(
        m,
        "native",
        local[:, 8].mean(),
        remote[:, 8].mean(),
        "different decisions",
        np.sum(local != remote),
    )
data = [x[1:] for x in main if x[0] == 600000] + load("clip")
for t in ("hopper", "walker"):

    def success(m, t=t):
        return np.array(
            [
                np.mean(v[0]["ok"][8])
                for task, name, s, n, v in sorted(data)
                if task == t and name == m
            ]
        )

    a, b = success("ppo"), success("drift")
    d = 100 * (b - a)
    print(
        t,
        a.mean(),
        b.mean(),
        d,
        d.mean(),
        np.mean(
            abs(np.array(list(itertools.product([-1, 1], repeat=10))) @ d)
            >= abs(d.sum())
        ),
    )
raw = functools.reduce(
    operator.iadd,
    [json.loads((D / f"../../geometry/prior_{i}.json").read_text()) for i in [0, 1]],
    [],
)
assert len({s for s, d, rs in raw}) == 10
x = np.array(
    [
        [[v[0] for v in results] for (diam, j, i), _, results in sorted(rs)]
        for s, d, rs in sorted(raw)
    ]
)
x = x.reshape(10, 3, 12, 5)
for j in range(3):
    assert np.array_equal(x[:, j, :, 1], x[:, j, :, 2 + j])
print("prior", x.sum((0, 2)), x.sum((0, 1, 2)))
print(
    "discordance",
    [
        (
            int(np.sum(x[:, :, :, 1] > x[:, :, :, k])),
            int(np.sum(x[:, :, :, 1] < x[:, :, :, k])),
        )
        for k in (0, 2, 3, 4)
    ],
)
rng = np.random.default_rng(9001)
w = rng.multinomial(10, [0.1] * 10, size=20000) / 10
b = rng.multinomial(12, [1 / 12] * 12, size=20000) / 12
z = np.einsum("bs,sij,bi->bj", w, x.mean(1), b, optimize=True) * 100
print("true minus fixed 3 mm", np.percentile(z[:, 1] - z[:, 3], [2.5, 97.5]))
