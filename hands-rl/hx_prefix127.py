"""Check irreversible strict failures before any residual policy can act."""

from multiprocessing import Pool

import numpy as np

import cg_core
from cg import write
from cg_refine import OUT, choose
from hx_early127 import PARAMS, make


def run(key):
    d, k = key
    cg_core.FRICTION = PARAMS
    b = make(d, k)
    out = []
    for p in dict.fromkeys((choose(d, 0), 0, 1)):
        for i in range(5):
            for j in range(6):
                b.reset((d, j, 127000000 + 100 * d + i), p)
                assert b.e.i == 300
                x = b.e.x[:300]
                off = np.flatnonzero(np.diff((x[:, 36] > 0).astype(int)) == -1)
                start = int(off[0] + 1) if len(off) else 0
                out.append(
                    [
                        [d, k, i, j, p],
                        start,
                        int(x[start:, 36].sum()),
                        int(x[:, 37].sum()),
                        float(x[:, 29:32].max()),
                        float(np.sort(x[start:, 29:32], axis=1)[:, 1].min()),
                        x[-1, 29:32].tolist(),
                    ]
                )
    return out


if __name__ == "__main__":
    keys = [
        (d, k) for d in (26, 28, 30) for k in ("round", "fillet90", "oval", "fillet65")
    ]
    with Pool(4, maxtasksperchild=1) as pool:
        write(OUT / "prefix127.json", pool.map(run, keys, chunksize=1))
