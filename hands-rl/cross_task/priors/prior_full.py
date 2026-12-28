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
from stage import reset

from envs import ENVS

CLIP = True
ROOT = Path(__file__).resolve().parents[1] / "prior_full"
TASKS = list(ENVS)
METHODS = ALGO_NAMES + ["ppo_e01", "ppo_e03", "branches"]
ARMS = [
    "none",
    "prior",
    "noise",
    "exact",
    "delay",
    "noisy_delay",
    "shift",
    "shift_prior",
    "native",
]
SEEDS = [1201, 1202, 1203]
BUDGET = {t: v["total_steps"] for t, v in ENVS_CFG.items()}


def signal(task, seed, B, device, amp, width):
    shape = (B, ENVS[task].act_dim)
    g = torch.Generator(device=device).manual_seed(410000 + seed)
    spread = (torch.rand(shape, generator=g, device=device) * 2 - 1) * 0.06
    noise = torch.randn(shape, generator=g, device=device) * 0.06
    bias = 0.12 + spread
    zero = torch.zeros_like(bias)
    return torch.stack(
        [
            torch.cat(
                [
                    bias,
                    spread,
                    -noise,
                    zero,
                    bias if i < 4 else zero,
                    bias if i < 4 else -noise,
                    -bias,
                    -bias - 0.12,
                    zero,
                ]
            )
            for i in range(16)
        ]
    )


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
        assert x[3] == x[8]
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
        if method == "branches" and n % 3 != 2:
            n += 1
            return {"eval_success": -1.0}
        with torch.random.fork_rng(devices=[] if str(dev) == "cpu" else [0]):
            value = evaluate(task, model, seed, dev)
        data.append(value)
        n += 1
        return {"eval_success": sum(value["ok"][-1]) / 64}

    train.evaluate = alignment.evaluate = capture
    if method == "branches":
        alignment.ROOT = target / "raw"
        alignment.experiment(task, seed)
        count = math.ceil(steps / 16384) * 16384
        assert len(data) == 6
    else:
        row = train.run(
            task, method, "dense", seed, steps, str(target / "raw"), device, True
        )
        count = row["total_steps"]
        assert len(data) == 1
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps([task, method, seed, count, data], allow_nan=False))
    temp.replace(output)
    print(tag, count, flush=True)


def safe(args):
    import traceback

    try:
        job(args)
    except Exception:  # noqa: BLE001 - report the failed cell and preserve other jobs
        print("FAILED", args, traceback.format_exc(), flush=True)


if __name__ == "__main__":
    group, workers, shards, rank = sys.argv[1:]
    gpu = ["sac", "td3", "sac_tr"]
    names = gpu if group == "gpu" else [a for a in METHODS if a not in gpu]
    jobs = [
        (t, m, s, BUDGET[t], "cuda" if group == "gpu" else "cpu")
        for s in SEEDS
        for m in names
        for t in TASKS
    ]
    with Pool(int(workers)) as pool:
        pool.map(safe, jobs[int(rank) :: int(shards)], chunksize=1)
