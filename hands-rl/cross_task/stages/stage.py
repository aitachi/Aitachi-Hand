"""Paired interventions on a frozen policy. No hidden parameter enters its input."""

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import alignment
import torch
import train
from algos import ALGO_NAMES
from configs import ENVS_CFG
from envs.grasp_seq import BASE_Y, L1, L2, L3, OBJ_HALF

from envs import ENVS

CLIP = False
ROOT = Path(__file__).resolve().parents[1] / "stage"
TASKS = list(ENVS)
METHODS = ALGO_NAMES + ["ppo_e01", "ppo_e03", "branches"]
ARMS = [
    "none",
    "early",
    "late",
    "both",
    "placebo",
    "shamE",
    "shamL",
    "scaled",
    "native",
]
SEEDS = [101, 202, 303]


def reset(task, seed, B, K, device):
    env = ENVS[task](B * K, 731000 + seed, device)
    env.set_progress(1.0)
    obs = env.reset()
    for field, value in vars(env).items():
        if torch.is_tensor(value) and value.ndim and value.size(0) == B * K:
            setattr(env, field, value[:B].repeat(K, *([1] * (value.ndim - 1))))
    if task == "graspseq":
        # Index the new object by episode and cycle, not by order of completion.
        spawn = env._spawn_object
        which = torch.zeros(B * K, dtype=torch.long, device=device)
        xmax = min(
            0.42,
            0.9 * math.sqrt(((L1 + L2 + L3) * 0.97) ** 2 - (BASE_Y - OBJ_HALF) ** 2),
        )
        draws = (
            torch.rand(
                B,
                32,
                device=device,
                generator=torch.Generator(device=device).manual_seed(seed + 791000),
            )
            * 2
            - 1
        ) * xmax

        def coupled(mask):
            spawn(mask)
            idx = mask.nonzero().flatten()
            env.obj[idx, 0] = draws[idx % B, which[idx]]
            which[mask] += 1

        env._spawn_object = coupled
    return env, obs[:B].repeat(K, 1)


def signal(task, seed, B, device, amp=0.18, width=8):
    shape = (2 * width, B, ENVS[task].act_dim)

    def draw(s):
        return (
            torch.randint(
                2,
                shape,
                generator=torch.Generator(device=device).manual_seed(s),
                device=device,
            ).float()
            * 2
            - 1
        )

    real, sham = draw(811000 + seed), draw(881000 + seed)
    zero = torch.zeros_like(real)
    early = real.clone()
    early[width:] = 0
    late = real - early
    f = sham.clone()
    f[width:] = 0
    return amp * torch.stack(
        [real, late, early, zero, real - sham, real - f, real - (sham - f), zero, zero],
        1,
    ).flatten(1, 2)


@torch.no_grad()
def evaluate(task, model, seed, device="cpu", B=64, amp=0.18, width=8):
    K = len(ARMS)
    env, obs = reset(task, seed, B, K, device)
    perturb = signal(task, seed, B, device, amp, width)
    active = torch.ones(K * B, dtype=torch.bool, device=device)
    score = torch.zeros(K * B, device=device)
    outcome = score.clone()
    length = score.clone()
    for t in range(env.max_steps):
        if model.kind == "sac":
            act = model.policy_net(obs).chunk(2, -1)[0].tanh()
        elif model.kind == "td3":
            act = model.act(obs, deterministic=True)
        else:
            act = model.policy.act(obs, deterministic=True)[0]
        if t == 0:
            assert torch.allclose(act, act[:B].repeat(K, 1), atol=2e-5)
        u = act.clone()
        if t < len(perturb):
            if not CLIP:
                u[:-B] = (1 - 2 * amp) * act[:-B]
            u += perturb[t]
            if CLIP:
                u.clamp_(-1, 1)
            assert u.abs().max() <= 1.00001
        obs, _, done, info = env.step(u)
        length += active
        score = torch.where(done & active, info["episode_success"].float(), score)
        outcome = torch.where(done & active, info["episode_outcome"].float(), outcome)
        active &= ~done
        if not active.any():
            break
    assert not active.any()
    data = {
        name: x.view(K, B).cpu().tolist()
        for name, x in [("ok", score), ("outcome", outcome), ("length", length)]
    }
    for x in data.values():
        assert x[3] == x[7]
    return data


def job(args):
    task, method, seed, steps, device = args
    torch.set_num_threads(1)
    conf = ENVS_CFG[task]
    conf.update(total_steps=steps, eval_every=10**9)
    tag = f"{task}_{method}_{seed}"
    target = ROOT / str(steps)
    target.mkdir(parents=True, exist_ok=True)
    output = target / (tag + ".json")
    if output.exists():
        return
    n = 0
    data = []

    def capture(env, reward, model, dev):
        nonlocal n
        if method == "branches" and n % 2 == 0:
            n += 1
            return {"eval_success": -1.0}
        with torch.random.fork_rng(devices=[] if str(dev) == "cpu" else [0]):
            value = evaluate(task, model, seed, dev)
        data.append(value)
        n += 1
        return {"eval_success": sum(value["ok"][-1]) / 64}

    train.evaluate = alignment.evaluate = capture
    if method == "branches":
        conf.update(total_steps=32768)
        alignment.ROOT = target / "raw"
        alignment.experiment(task, seed)
        count = 32768
        assert len(data) == 6
    else:
        row = train.run(
            task, method, "dense", seed, steps, str(target / "raw"), device, True
        )
        count = row["total_steps"]
        assert len(data) == 1
    output.write_text(json.dumps([task, method, seed, count, data], allow_nan=False))
    print(tag, count, flush=True)


if __name__ == "__main__":
    group = sys.argv[1]
    workers = int(sys.argv[2])
    steps = int(sys.argv[3])
    names = (
        ["sac", "td3", "sac_tr"]
        if group == "gpu"
        else [a for a in METHODS if a not in ["sac", "td3", "sac_tr"]]
    )
    if group == "probe":
        names = ["ppo", "trpo"]
    shards = int(sys.argv[4])
    i = int(sys.argv[5])
    tasks = [
        (t, m, s, steps, "cuda" if group == "gpu" else "cpu")
        for s in SEEDS
        for m in names
        for t in TASKS
    ]
    with Pool(workers) as pool:
        pool.map(job, tasks[i::shards], chunksize=1)
