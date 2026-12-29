"""Paired potential outcomes. Downstream routing sees only the pilot and price."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from algos.nets import GaussianActor, mlp
from fit import tasks, train
from stage import reset

arms = [
    "prior",
    "reject",
    "noisy",
    "exact",
    "delay",
    "drop",
    "drift",
    "joint",
    "early",
    "late",
    "stored",
    "proxy",
    "native",
]


def panel(s, t, d):
    rng = np.random.default_rng(s + 820000 + tasks.index(t) * 5000)
    mag = rng.uniform(0.06, 0.18, (128, d)) + np.repeat([0, 0, 0.12, 0.12], 32)[:, None]
    b = mag * np.repeat([1, -1, 1, -1], 32)[:, None]
    z = b.mean(1) + rng.normal(0, 0.14, 128)
    noisy = b + rng.normal(0, 0.06, b.shape)
    ok = rng.random((128, 1)) >= 0.10
    v = np.zeros_like(b)

    def pack(wait):
        # Stored exact information may not influence motor commands for first eight steps.
        return np.stack(
            [
                np.full_like(b, 0.12),
                v,
                noisy,
                b,
                v if wait else b,
                b * ok,
                b + 0.06,
                v if wait else (noisy + 0.06) * ok,
                b,
                v,
                v,
                np.broadcast_to(z[:, None], b.shape),
                v,
            ]
        )

    C = np.stack([pack(k < 4) for k in range(16)]).clip(-0.30, 0.30)
    C[8:, 8] = 0
    C[8:, 9] = b
    C[8:, 10] = C[8:, 3]
    perturb = b - C
    perturb[:, -1] = 0
    assert np.array_equal(perturb[:, 9], perturb[:, 10]) and np.all(perturb[:, 3] == 0)
    return z, torch.tensor(perturb, dtype=torch.float32).flatten(1, 2)


@torch.no_grad()
def score(file):
    t, m, s = file.stem.split("_")
    s = int(s)
    K = len(arms)
    B = 128
    torch.manual_seed(0)
    env, x = reset(t, 10000 * tasks.index(t) + s, B, K, "cpu")
    d = env.act_dim
    z, noise = panel(s, t, d)
    if m in ("sac", "td3"):
        model = mlp(env.obs_dim, (256, 256), d * (1 + (m == "sac")))
    else:
        model = GaussianActor(env.obs_dim, d)
    with np.load(file, allow_pickle=False) as w:
        model.load_state_dict({k: torch.from_numpy(w[k]) for k in model.state_dict()})
        steps = int(w["nsteps"])
        budget = train.ENVS_CFG[t]["total_steps"] if m == "ppo" else 16384
        assert steps == ((budget + 16383) // 16384) * 16384
        meta = [
            steps,
            str(w["version"]),
            str(w["device"]),
            hashlib.sha256(file.read_bytes()).hexdigest(),
        ]
    live = torch.ones(K * B, dtype=torch.bool)
    wins = torch.zeros_like(live)
    length = torch.zeros_like(live, dtype=torch.long)
    for k in range(env.max_steps):
        actions = []
        for block in x.split(B):
            if m == "sac":
                a = model(block).chunk(2, -1)[0].tanh()
            elif m == "td3":
                a = model(block).clamp(-1, 1)
            else:
                a = model.act(block, deterministic=True)[0]
            actions.append(a)
        u = torch.cat(actions)
        if k == 0:
            assert torch.equal(u, u[:B].repeat(K, 1))
        if k < 16:
            u = (u + noise[k]).clamp(-1, 1)
        assert torch.isfinite(u).all() and u.abs().max() <= 1
        x, _, done, info = env.step(u)
        wins |= done & live & info["episode_success"].bool()
        length += live
        live &= ~done
        if not live.any():
            break
    assert not live.any()
    a = wins.view(K, B).int().numpy()
    h = length.view(K, B).numpy()
    for arr in (a, h):
        assert np.array_equal(arr[3], arr[12]) and np.array_equal(arr[9], arr[10])
    out = Path("out") / file.name
    out.parent.mkdir(exist_ok=True)
    temp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp, z=z, y=a.astype("u1"), length=h.astype("i2"), arms=arms, meta=meta
    )
    temp.replace(out)
    print(file, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rank, count = map(int, sys.argv[1:])
    for f in sorted(Path("actors").glob("*.npz")):
        t, m, s = f.stem.split("_")
        if (int(s) + tasks.index(t)) % count == rank and not (
            Path("out") / f.name
        ).exists():
            score(f)
