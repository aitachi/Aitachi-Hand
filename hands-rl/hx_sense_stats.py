"""Paired crossed bootstrap on policy seeds and starting positions."""

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "geometry"
pairs = [(2, 1), (3, 1), (4, 1), (5, 1), (2, 6), (2, 8), (2, 10), (2, 11), (1, 0)]


def panel(part):
    rows = json.loads((OUT / f"sense_{part}.json").read_text())
    assert len(rows) == (432, 180, 324)[part]
    keys = [tuple(k) for k, v in rows]
    assert len(keys) == len(set(keys))
    ss = sorted({k[0] for k in keys})
    ids = sorted({(k[1], k[3]) for k in keys})
    assert (len(ss), len(ids)) == [(3, 6), (10, 6), (3, 6)][part]
    x = np.array(
        [
            [
                [
                    [r[0] for r in v]
                    for (s, d, shape, i, j), v in rows
                    if s == seed and (d, i) == loc
                ]
                for loc in ids
            ]
            for seed in ss
        ],
        np.int32,
    )
    assert x.shape == (len(ss), 6, (24, 3, 18)[part], 12) and np.isin(x, [0, 1]).all()
    return x


def run(part, gpu):
    a = panel(part)
    x = np.ascontiguousarray(
        np.stack([(a[..., l] - a[..., r]).sum(2) for l, r in pairs]), dtype=np.int32
    )
    m, s, b = x.shape
    rng = np.random.default_rng(9021 + part)
    n = 100000
    seeds = rng.integers(s, size=(n, s), dtype=np.int32)
    pos = rng.integers(b, size=(n, b), dtype=np.int32)

    def cpu(k):
        return np.stack(
            [z[seeds[:k, :, None], pos[:k, None, :]].sum((1, 2)) for z in x]
        )

    if gpu:
        import pyopencl as cl

        device = next(
            d
            for p in cl.get_platforms()
            for d in p.get_devices(device_type=cl.device_type.GPU)
        )
        ctx = cl.Context([device])
        queue = cl.CommandQueue(ctx)
        code = cl.Program(
            ctx,
            """
        __kernel void sample(__global int*x,__global int*seeds,__global int*pos,__global int*out,int S,int B){
          int i=get_global_id(0), j=get_global_id(1), v=0;
          for(int k=0;k<S;k++)for(int t=0;t<B;t++)
            v+=x[(j*S+seeds[i*S+k])*B+pos[i*B+t]];
          out[j*get_global_size(0)+i]=v;
        }""",
        ).build()
        flags = cl.mem_flags
        args = [
            cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=v)
            for v in (x, seeds, pos)
        ]
        res = np.empty((m, n), dtype=np.int32)
        out = cl.Buffer(ctx, flags.WRITE_ONLY, res.nbytes)
        code.sample(queue, (n, m), None, *args, out, np.int32(s), np.int32(b))
        cl.enqueue_copy(queue, res, out).wait()
        assert np.array_equal(res[:, :512], cpu(512))
    else:
        res = cpu(n)
    scale = 100 / (s * b * a.shape[2])
    return [
        [l, r, float(z.sum() * scale), *np.percentile(v * scale, [2.5, 97.5]).tolist()]
        for (l, r), z, v in zip(pairs, x, res)
    ]


if __name__ == "__main__":
    part = int(sys.argv[1])
    stats = run(part, "gpu" in sys.argv)
    p = OUT / f"sense_stats_{part}.json"
    if "gpu" in sys.argv:
        p.write_text(json.dumps(stats))
    else:
        assert json.loads(p.read_text()) == stats
    print(stats)
