"""Train individual validation motor cohorts after lock, never adapt sensing weights."""

import sys
import time

from world import BASE, R, np, t

sys.path.insert(0, str(BASE / "bound"))
from motor_fit import run


def train(j):
    assert (R.parent / "lock.json").exists() and 1 <= j <= 24
    p = R / f"test{j}.npz"
    assert not p.exists()
    start = time.perf_counter()
    d = run(9000 + j, [6, 7, 8], 1, 6144, 8, 24)
    np.savez(
        p,
        **{k: d[k] for k in ["task", "w", "seed", "method", "curve", "kl"]},
        seconds=time.perf_counter() - start,
    )
    print(j, flush=True)


if __name__ == "__main__":
    t.set_default_device("cuda")
    for j in sys.argv[1:]:
        train(int(j))
