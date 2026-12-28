"""Fit dimensionless support deficits from angular scans on NVIDIA OpenCL."""

import sys

import numpy as np

from rx_low import OUT, write


def target(theta, s):
    n = 6 if s == "hex" else 64
    a = np.arange(n) * 2 * np.pi / n
    b = {"hex": 1, "oval": 0.96, "mild": 0.99, "polygon": 1}[s]
    return (
        np.max(
            np.cos(theta[..., None]) * np.cos(a)
            + b * np.sin(theta[..., None]) * np.sin(a),
            axis=-1,
        )
        - 1
    )


def fit(i):
    import pyopencl as cl

    gpu = next(
        d for p in cl.get_platforms() for d in p.get_devices() if "NVIDIA" in d.name
    )
    ctx = cl.Context([gpu])
    q = cl.CommandQueue(ctx)
    kernel = (
        cl.Program(
            ctx,
            """
 __kernel void fit(__global const float *x,__global float *out){
 uint i=get_global_id(0),s=7321u*(i+1u);
 float w[9]={0};
 for(int t=0;t<8192;t++){
 s^=s<<13;s^=s>>17;s^=s<<5;
 int k=(s&2047u)*10;
 float err=x[k+9];
 for(int j=0;j<9;j++)err-=w[j]*x[k+j];
 for(int j=0;j<9;j++)w[j]+=.06f/(1.f+.003f*t)*err*x[k+j];
 }
 for(int j=0;j<9;j++)out[9*i+j]=w[j];}
 """,
        )
        .build()
        .fit
    )
    rng = np.random.default_rng(514 + i)
    results = {}
    for shape, h in [("hex", 6), ("oval", 2), ("mild", 2), ("polygon", 64)]:
        x = rng.uniform(-np.pi, np.pi, 2048)
        z = np.c_[np.cos(x[:, None] * h * np.arange(9)), target(x, shape)].astype("f")
        mf = cl.mem_flags
        src = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=z)
        w = np.empty((1024, 9), "f")
        dst = cl.Buffer(ctx, mf.WRITE_ONLY, w.nbytes)
        kernel(q, (1024,), None, src, dst)
        cl.enqueue_copy(q, w, dst).wait()
        c = w.mean(0)
        t = np.linspace(-np.pi, np.pi, 4097)
        err = np.cos(t[:, None] * h * np.arange(9)) @ c - target(t, shape)
        results[shape] = [
            h,
            c.tolist(),
            float(np.sqrt(np.mean(err**2)) * 14),
            float(np.max(abs(err)) * 14),
        ]
    OUT.mkdir(exist_ok=True)
    write(
        OUT / f"scan{i}.json", {"device": gpu.name, "seed": 514 + i, "models": results}
    )
    print(i, gpu.name, [round(r[2], 5) for r in results.values()])


if __name__ == "__main__":
    fit(int(sys.argv[1]))
