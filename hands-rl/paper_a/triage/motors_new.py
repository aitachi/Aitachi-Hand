"""Independent transfer motor blocks after acquisition lock."""

import sys

from lock import verify
from train import ROOT, R, np, t

sys.path.insert(0, str(ROOT / "bound"))
from motor_fit import run


def load():
    vals = []
    for i in range(24):
        with np.load(R / f"motor{i}.npz") as d:
            assert (d["seed"] == 9101 + i).all() and d["kl"].max() <= 0.010001
            assert np.array_equal(d["method"], np.repeat(np.arange(5), 3))
            vals.append(tuple(t.as_tensor(d[k]) for k in ("task", "method", "w")))
    return tuple(t.cat(xs) for xs in zip(*vals, strict=True))


if __name__ == "__main__":
    verify()
    t.set_default_device("cuda")
    for j in range(24):
        p = R / f"motor{j}.npz"
        if p.exists():
            continue
        z = run(9101 + j, [6, 7, 8], 1, 6144, 8, 24)
        np.savez(p, **{k: z[k] for k in ("task", "method", "w", "kl", "seed", "curve")})
        print(j, flush=True)
