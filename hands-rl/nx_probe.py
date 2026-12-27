"""Independent same-material bench probe. SI units, calibrated mass/radius."""

import sys

import mujoco as mj
import numpy as np

from nx_search import OUT, write


def probe(mu, rho):
    x = f'<mujoco><option timestep=".001" cone="elliptic" impratio="50"/><default><geom condim="6" friction="{mu} .0002 {rho}" solref=".005 1"/></default><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .005"><freejoint/><geom type="box" size=".03 .03 .005"/></body><body pos="0 .2 .015"><freejoint/><geom type="sphere" size=".015"/></body></worldbody></mujoco>'
    m = mj.MjModel.from_xml_string(x)
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=60)
    d.qvel[[0, 6, 10]] = [2, 1, 1 / 0.015]
    mj.mj_step(m, d, nstep=100)
    return d.qvel[[0, 6]].copy()


def fit(i):
    import pyopencl as cl

    gpu = next(
        d for p in cl.get_platforms() for d in p.get_devices() if "NVIDIA" in d.name
    )
    ctx = cl.Context([gpu])
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(810 + i)
    y = rng.uniform(-1, 1, (1024, 2))
    x = np.array([probe(1.1 + 0.16 * u, 0.00225 + 0.001 * v) for u, v in y])
    x += rng.normal(size=x.shape) * [0.013, 0.003]
    mean = x.mean(0)
    std = x.std(0)
    data = np.c_[(x - mean) / std, y].astype("f")
    mf = cl.mem_flags
    src = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=data)
    weights = np.empty((2048, 2, 3), "f")
    dest = cl.Buffer(ctx, mf.WRITE_ONLY, weights.nbytes)
    kernel = cl.Program(
        ctx,
        """
    __kernel void train(__global const float4 *z,__global float *out){
      uint i=get_global_id(0),s=123471u*(i+1u);
      float3 w=(float3)(0.f);
      for(int t=0;t<4096;t++){
        s^=s<<13;s^=s>>17;s^=s<<5;
        float4 a=z[s&1023u];float3 f=(float3)(a.x,a.y,1.f);
        w+=.035f/(1.f+t*.002f)*((i%2?a.w:a.z)-dot(w,f))*f;
      }
      vstore3(w,i,out);
    }""",
    ).build()
    kernel.train(queue, (4096,), None, src, dest)
    cl.enqueue_copy(queue, weights, dest).wait()
    w = weights.mean(0)
    preds = np.c_[data[:, :2], np.ones(len(data))] @ w.T
    assert (
        np.max(
            np.abs(
                preds
                - (
                    np.c_[data[:, :2], np.ones(len(data))]
                    @ np.linalg.lstsq(
                        np.c_[data[:, :2], np.ones(len(data))], y, rcond=None
                    )[0]
                )
            )
        )
        < 0.05
    )
    OUT.mkdir(exist_ok=True)
    location = OUT / "audit" if i == 0 else OUT
    location.mkdir(exist_ok=True)
    write(
        location / f"fit_{i}.json",
        {
            "device": gpu.name,
            "seed": 810 + i,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "w": w.tolist(),
        },
    )
    print(gpu.name, w)


if __name__ == "__main__":
    fit(int(sys.argv[1]))
