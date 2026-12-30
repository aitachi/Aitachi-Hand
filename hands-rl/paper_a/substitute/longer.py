"""Transfer a residual interpolation rule to native neural GAE updates."""

import sys, json

sys.path.insert(0, "control")
import train, torch as t
from algos.nets import Rollout
from configs import ENVS_CFG
from pathlib import Path

old = Rollout.gae


@t.no_grad()
def gae(self, *args, **kwargs):
    adv, ret = old(self, *args, **kwargs)
    T, B = self.r.shape

    def fold(x):
        return x.reshape(T, 2, B // 2, -1).transpose(0, 1).reshape(2, -1, x.shape[-1])

    x = fold(self.obs.tanh())
    time = (
        t.linspace(-1, 1, T).repeat_interleave(B // 2)[None, :, None].expand(2, -1, 1)
    )
    x = t.cat([x, x.square(), time, x * time, t.ones_like(time)], 2)
    target = fold(adv[..., None])
    g = x.transpose(1, 2) @ x
    v = x.transpose(1, 2) @ target
    beta = t.linalg.solve(g + 0.35 * t.eye(x.shape[-1]), v)
    d = x @ beta.flip(0)
    u = (d * target).view(2, T, B // 2).mean(1).flatten()
    gate = ((u.mean() - 0.5 * u.std() / B**0.5) / (d.square().mean() + 1e-7)).clamp(
        0, 1.2
    )
    pooled = t.linalg.solve(g.sum(0) + 0.7 * t.eye(x.shape[-1]), v.sum(0))
    correction = (x @ pooled).view(2, T, B // 2).transpose(0, 1).reshape(T, B)
    return adv - gate * correction, ret


if __name__ == "__main__":
    # One seed block per process. No selection or optimization between blocks.
    i = int(sys.argv[1])
    task = list(ENVS_CFG)[i % 5]
    seed = 8910 + i // 5
    for method in ["ppo", "a2c", "trpo"]:
        for j in range(2):
            Rollout.gae = gae if j else old
            root = f"longer/{j}"
            path = Path(root) / task / f"{method}_dense_s{seed}.json"
            if not path.is_file():
                train.run(
                    task,
                    method,
                    "dense",
                    seed,
                    total_steps=ENVS_CFG[task]["total_steps"],
                    out_root=root,
                    device_name="cpu",
                    quiet=True,
                )
    print("block", i, flush=True)
