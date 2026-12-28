"""Paired crossed resampling of diameters and seeds via OpenCL, with independent CPU checks."""

import sys

import numpy as np
import pyopencl as cl

from cg import read, write
from hx import OUT

kernel = """
__kernel void paired(__global int *diff,__global int *ds,__global int *ss,__global int *out){
 int n=get_global_id(0),count=0;
 for(int s=0;s<4;++s) for(int j=0;j<7;++j){
   int start=(ss[4*n+s]*7+ds[7*n+j])*80;
   for(int k=0;k<80;++k)count+=diff[start+k];
 }
 out[n]=count;
}
"""


def run(alg):
    rows = [read(OUT / f"test_{alg}_{s}.json") for s in [11, 22, 33, 44]]
    base = read(OUT / "test_zero.json")
    assert all([r["case"] for r in b] == [r["case"] for r in base] for b in rows)
    diff = np.array(
        [[int(x["ok"]) - int(y["ok"]) for x, y in zip(b, base)] for b in rows], np.int32
    )
    n = 100000
    rng = np.random.default_rng(863)
    d = rng.integers(7, size=(n, 7), dtype=np.int32)
    s = rng.integers(4, size=(n, 4), dtype=np.int32)
    device = next(
        v
        for platform in cl.get_platforms()
        for v in platform.get_devices(device_type=cl.device_type.GPU)
    )
    ctx = cl.Context([device])
    queue = cl.CommandQueue(ctx)
    code = cl.Program(ctx, kernel).build()
    flags = cl.mem_flags
    values = np.empty(n, np.int32)
    buf = cl.Buffer(ctx, flags.WRITE_ONLY, values.nbytes)
    args = [
        cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=v)
        for v in (diff, d, s)
    ]
    code.paired(queue, (n,), None, *args, buf)
    cl.enqueue_copy(queue, values, buf).wait()
    ref = diff.reshape(4, 7, 80).sum(2)[s[:, :, None], d[:, None, :]].sum((1, 2))
    assert np.array_equal(ref, values)
    write(
        OUT / f"gpu_{alg}.json",
        {
            "device": device.name,
            "n": n,
            "agree": True,
            "pp": float(100 * diff.mean()),
            "ci": np.quantile(values * 100 / 2240, [0.025, 0.975]).tolist(),
        },
    )


if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(a)
