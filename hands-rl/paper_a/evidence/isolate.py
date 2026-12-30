import sys, json

sys.path.insert(0, "control")
import train, torch as t
from algos.nets import Rollout
from configs import ENVS_CFG
from pathlib import Path

original = train.make_algo
old = Rollout.gae


def make(*args):
    global actor
    alg = original(*args)
    actor = alg.policy
    return alg


train.make_algo = make


@t.no_grad()
def residual(self, *args, **kwargs):
    adv, ret = old(self, *args, **kwargs)
    T, B = adv.shape

    def fold(x):
        return x.reshape(T, 2, B // 2, -1).transpose(0, 1).reshape(2, -1, x.shape[-1])

    x = fold(self.obs.tanh())
    h = actor.body(self.obs)
    mu, ls = actor.dist_params(self.obs)
    influence = ((self.pre_a - mu) * (-2 * ls).exp()).square().sum(-1) * (
        1 + h.square().sum(-1)
    )
    w = fold((influence / influence.mean().clamp_min(1e-6)).clamp(max=6)[..., None])
    time = (
        t.linspace(-1, 1, T).repeat_interleave(B // 2)[None, :, None].expand(2, -1, 1)
    )
    x = t.cat([x, x.square(), time, x * time, t.ones_like(time)], 2)
    y = fold(adv[..., None])
    wt = t.ones_like(w) if arm == "uniform" else 0.35 + 0.65 * w
    xt = (x * wt).transpose(1, 2)
    g = xt @ x
    v = xt @ y
    eye = t.eye(x.shape[-1])
    pred = x @ t.linalg.solve(g + 0.35 * eye, v).flip(0)
    # relative disagreement measured on the same states
    own = x @ t.linalg.solve(g + 0.35 * eye, v)
    instability = (wt * (own - pred).square()).mean() / (
        (wt * y.square()).mean() + 1e-7
    )
    lam = (
        0.35 * (1 + 100 * instability.clamp(max=1))
        if arm in ("adaptive", "lambda")
        else 0.35
    )
    u = (wt * y * pred).reshape(2, T, B // 2).mean(1).flatten()
    gate = (
        (
            (u.mean() - 0.5 * u.std() / B**0.5) / ((wt * pred.square()).mean() + 1e-7)
        ).clamp(0, 1)
        if arm in ("adaptive", "gate")
        else 1.0
    )
    pooled = t.linalg.solve(g.sum(0) + 2 * lam * eye, v.sum(0))
    correction = (x @ pooled).view(2, T, B // 2).transpose(0, 1).reshape(T, B)
    logs.append([float(gate), float(lam), float(instability), float(self.r.mean())])
    return adv - gate * correction, ret


def baseline(self, *args, **kw):
    logs.append([0, 0, 0, float(self.r.mean())])
    return old(self, *args, **kw)


evaluate = train.evaluate


def synced(*args):
    t.manual_seed(710000 + seed)
    return evaluate(*args)


train.evaluate = synced
jobs = [("walker", "ppo", i) for i in range(20)] + [
    (e, m, i)
    for i in range(8)
    for e, m in [
        ("walker", "trpo"),
        ("walker", "a2c"),
        ("nav", "ppo"),
        ("hopper", "ppo"),
        ("grasp", "ppo"),
        ("graspseq", "ppo"),
    ]
]
if __name__ == "__main__":
    t.set_num_threads(1)
    train.torch.set_num_threads = lambda n: None
    for code in map(int, sys.argv[1:]):
        e, m, i = jobs[code]
        seed = 15700 + i
        ENVS_CFG[e]["eval_every"] = 10**9
        for arm in ["lambda", "gate", "uniform"]:
            fn = Path(f"records/{code}_{arm}.json")
            if fn.exists():
                continue
            logs = []
            Rollout.gae = baseline if arm == "base" else residual
            z = train.run(
                e,
                m,
                "dense",
                seed,
                out_root=f"raw/{arm}",
                device_name="cpu",
                quiet=True,
            )
            fn.write_text(json.dumps(dict(z, trace=logs, arm=arm), allow_nan=False))
        print(code, flush=True)
