"""Two control windows. Each branch contains only feasible observation histories."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from algos.nets import GaussianActor, mlp
from stage import reset

from full import TASKS, train

FIRST = "PRMD"
NEXT = ["PRMD", "PRMD", "PRMDCF", "PRMDCF"]
PATHS = [a + b for a, opts in zip(FIRST, NEXT, strict=True) for b in opts] + [
    "XX",
    "NN",
]
B = 128
K = len(PATHS)
FUSION = (
    ["RR", "DD", "MM", "AA"] + [a + b for a in "VA" for b in "VTSBRCUE"] + ["XX", "NN"]
)
assert len(FUSION) == K


def signal(t, s, d, condition="nominal"):
    rng = np.random.default_rng(1460000 + TASKS.index(t) * 10000 + s)
    group = np.repeat(np.arange(8), B // 8)
    sign = np.where(group % 2, -1, 1)
    size = rng.uniform(0.06, 0.18, (B, d)) + 0.12 * ((group // 2) % 2)[:, None]
    a = size * sign[:, None]
    b = a * np.where(group >= 4, -1, 1)[:, None]
    bias = np.stack([a, b])
    pilot = bias.mean(-1) + rng.normal(0, 0.14, (2, B))
    sensor = bias + rng.normal(0, 0.06, (2, B, d))
    fusion = condition.startswith("fusion")
    condition = condition.removeprefix("fusion_")
    if condition == "noisy":
        sensor = bias + 2 * (sensor - bias)
    elif condition == "offset":
        sensor += 0.08
    elif condition == "drop":
        sensor *= rng.random((2, B, 1)) >= 0.25
    elif condition == "stale":
        # The instrument reports the previous window (zero before onset).
        sensor[1] = sensor[0]
        sensor[0] = 0
    elif condition not in ("nominal", "fusion"):
        raise ValueError(condition)
    shrunk = 0.5 * sensor + 0.5 * sensor.mean(-1, keepdims=True)

    if fusion:
        from estimator import pairs

        v = pairs(sensor, pilot, FUSION)
        perturb = bias[:, None] - v.clip(-0.30, 0.30)
        perturb[:, -2:] = 0
        stats = np.stack([sensor[0].mean(1), sensor[0].std(1)], axis=1)
        return (
            pilot.T,
            stats,
            torch.as_tensor(perturb, dtype=torch.float32).flatten(1, 2),
        )

    def correct(t, option, first):
        if option == "M":
            return sensor[t]
        if option == "D":
            return shrunk[t]
        if option == "C":
            return correct(0, first, first)
        if option == "F":
            return sensor.mean(0)
        if option == "P":
            return np.full_like(a, 0.12)
        if option == "R":
            return np.zeros_like(a)
        if option in ("X", "N"):
            return bias[t]
        raise ValueError(option)

    v = np.stack(
        [[correct(time, path[time], path[0]) for path in PATHS] for time in range(2)]
    )
    perturb = bias[:, None] - v.clip(-0.30, 0.30)
    assert (perturb[:, -2:] == 0).all()
    stats = np.stack([sensor[0].mean(1), sensor[0].std(1)], axis=1)
    return pilot.T, stats, torch.as_tensor(perturb, dtype=torch.float32).flatten(1, 2)


def checkpoint(t, m, s):
    if m == "ppo" and s < 3301:
        return (
            Path("../a145")
            / ("fresh" if s > 3200 else ".")
            / "actors"
            / f"{t}_{m}_{s}.npz"
        )
    return Path("models") / f"{t}_{m}_{s}.npz"


@torch.no_grad()
def run(t, m, s, condition="nominal"):
    paths = FUSION if condition.startswith("fusion") else PATHS
    folder = "episodes" if condition == "nominal" else condition
    target = Path(folder) / f"{t}_{m}_{s}.npz"
    if target.exists():
        return
    f = checkpoint(t, m, s)
    torch.manual_seed(0)
    env, x = reset(t, 200000 + TASKS.index(t) * 10000 + s, B, K, "cpu")
    z, first, noise = signal(t, s, env.act_dim, condition)
    net = (
        mlp(env.obs_dim, (256, 256), env.act_dim * (1 + (m == "sac")))
        if m in ("td3", "sac")
        else GaussianActor(env.obs_dim, env.act_dim)
    )
    with np.load(f, allow_pickle=False) as w:
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in net.state_dict()})
        steps = int(w["nsteps"])
        n = train.ENVS_CFG[t]["total_steps"]
        unit = 64 if m in ("sac", "td3") else 16384
        assert steps == (n + unit - 1) // unit * unit
        updates = int(w["updates"]) if "updates" in w else 0
        if unit == 64:
            assert updates == (steps // 64 - 62) * 16
        meta = [
            steps,
            str(w["version"]),
            str(w["device"]),
            updates,
            hashlib.sha256(f.read_bytes()).hexdigest(),
        ]
    live = torch.ones(K * B, dtype=torch.bool)
    length = torch.zeros_like(live, dtype=torch.int32)
    wins = torch.zeros_like(live)
    for i in range(env.max_steps):

        def decision(block, model=net):
            if m == "sac":
                return model(block).chunk(2, -1)[0].tanh()
            if m == "td3":
                return model(block).clamp(-1, 1)
            return model.act(block, deterministic=True)[0]

        u = torch.cat([decision(b) for b in x.split(B)])
        if i == 0:
            assert torch.equal(u, u[:B].repeat(K, 1))
            start = x[:B].clone()
            initial = u[:B].abs().mean(1).numpy()
        if i == 8:
            mid = []
            for a in "RDMAV" if condition.startswith("fusion") else FIRST:
                indices = [j for j, p in enumerate(paths) if p[0] == a]
                j = indices[0]
                sel = live.view(K, B)[j]
                for q in indices:
                    assert torch.equal(sel, live.view(K, B)[q])
                    assert torch.equal(
                        x.view(K, B, -1)[j, sel], x.view(K, B, -1)[q, sel]
                    )
                v = u.view(K, B, -1)[j].abs().mean(1)
                delta = (x.view(K, B, -1)[j] - start).abs().mean(1)
                mid.append(
                    torch.stack([v, delta], 1).masked_fill(~sel[:, None], 0).numpy()
                )
        if i < 16:
            u = (u + noise[i // 8]).clamp(-1, 1)
        assert torch.isfinite(u).all() and u.abs().max() <= 1
        x, _, done, info = env.step(u)
        wins |= done & live & info["episode_success"].bool()
        length += live
        live &= ~done
        if i >= 8 and not live.any():
            break
    assert not live.any()
    y = wins.numpy().reshape(K, B).T.astype("u1")
    h = length.numpy().reshape(K, B).T.astype("i2")
    for data in y, h:
        assert np.array_equal(data[:, -2], data[:, -1])
    target.parent.mkdir(exist_ok=True)
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        paths=paths,
        z=z,
        first=first,
        x=initial,
        mid=np.stack(mid, 1),
        y=y,
        h=h,
        meta=meta,
    )
    tmp.replace(target)
    print("SCORED", target, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode, rank, count = sys.argv[1:]
    seeds = {
        "cal": [3001, 3002, 3003],
        "dev": range(3201, 3211),
        "test": range(3101, 3111),
        "repeat": range(3301, 3311),
    }[mode]
    algs = ["ppo", "trpo", "a2c", "sac", "td3"] if mode == "test" else ["ppo"]
    keys = [(t, m, s) for s in seeds for t in TASKS for m in algs]
    for key in keys[int(rank) :: int(count)]:
        if checkpoint(*key).exists():
            run(*key)
