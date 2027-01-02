"""Lagged evaluation of the unselected optimizer update, with no fresh probes."""

import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch as t
import train as tr
from analyze import locked, inference

NAMES = ["fixed", "dynamic", "lag", "conservative"]


def contrast(z, e, residual, previous, current):
    # [policy, seed, lane, candidate, trajectory, time]
    dw = (previous - current).reshape(-1, tr.D, 1)
    h = (z.flatten(1, 2) @ dw).reshape_as(e) / tr.SIG
    ratio = (h * (e - 0.5 * h)).clamp(-20, 20).exp()
    shaped = ratio.view(3, -1, 4, 2, tr.B, tr.H)
    diff = shaped.clamp(0.8, 1.2).diff(dim=3).squeeze(3)
    a = residual.view_as(shaped)[:, :, :, 0]
    return (diff * a).mean(-1), ((shaped - 1).abs() > 0.2).float().sum(3).mean((-1, -2))


def run(task, first=6100, directory="lag"):
    start = time.perf_counter()
    ids = list(range(first, first + 24))
    root = Path(directory)
    choice = locked().query("task==@task").set_index("algo")
    ids2 = [
        [tr.ARMS.index(choice.loc[a, k]) for k in ["fixed", "dynamic"]] * 4
        for a in tr.ALG
    ]
    arm = t.tensor(ids2, device="cuda")[:, None, :].expand(-1, 24, -1).reshape(-1)
    state = tr.init(ids)
    total = t.zeros(3, 24, 4, device="cuda")
    uncertainty = t.zeros_like(total)
    previous = state[0]
    logs = []
    for it in range(128):
        pick = total > 0
        pick[:, :, 0] = False
        pick[:, :, 1] = True
        pick[:, :, 3] = total[:, :, 3] > uncertainty[:, :, 3].sqrt()
        panel = tr.random_panel(task, ids, it, 128, 0)
        if it == 0:
            sim = tr.GraphRollout(task, state[0], panel, False)
        z, e, r = sim(state[0], panel)
        adv, _ = tr.critic(z, e, r, arm)
        value, clip = contrast(z, e, adv, previous, state[0])
        total = 0.8 * total + value.mean(-1)
        uncertainty = 0.64 * uncertainty + value.var(-1) / tr.B
        candidate, _ = tr.update(state, z, e, adv, it)
        previous = candidate[0]
        state = tuple(
            t.where(
                pick[: len(x), :, :, None], x[:, :, 1::2], x[:, :, ::2]
            ).repeat_interleave(2, 2)
            for x in candidate
        )
        logs.append(
            t.stack(
                [
                    r.mean((1, 2)).view(3, 24, 4, 2)[..., 0],
                    pick.float(),
                    clip,
                    value.mean(-1),
                    total,
                    uncertainty,
                ],
                -1,
            )
        )
    weights = state[0][:, :, ::2]
    out = tr.rollout(
        task, weights, tr.random_panel(task, ids, 128, 512, 1), False, False
    )
    final = t.stack(tr.stats(out), -1).cpu().numpy()
    trace = t.stack(logs).cpu().numpy()
    assert (
        np.isfinite(final).all()
        and np.isfinite(trace).all()
        and not trace[0, ..., 2:].any()
    )
    np.save(root / (task + ".npy"), weights.cpu().numpy())
    np.save(root / (task + "_trace.npy"), trace)
    print(task, time.perf_counter() - start, flush=True)
    data = []
    for a, s, m in np.ndindex(3, 24, 4):
        train, gate, clip = trace[:, a, s, m, :3].mean(0)
        data.append(
            dict(
                task=task,
                algo=tr.ALG[a],
                seed=ids[s],
                arm=NAMES[m],
                final=final[a, s, m, 0],
                tail=final[a, s, m, 1],
                train=train,
                gate=gate,
                clip=clip,
            )
        )
    return data


def analyze():
    d = pd.read_csv("lag/results.csv")
    print(d.groupby("arm")[["gate", "clip", "train", "final"]].mean())
    tab = d.pivot(index=["task", "algo", "seed"], columns="arm", values="final")
    rows = []
    for a, b in [
        ("conservative", "fixed"),
        ("conservative", "dynamic"),
        ("lag", "fixed"),
        ("lag", "conservative"),
    ]:
        rows.append(
            dict(arm=a, ref=b, **inference((tab[a] - tab[b]).groupby("seed").mean()))
        )
    out = pd.DataFrame(rows)
    out["holm"] = (out.p[:2].sort_values() * [2, 1]).cummax().clip(upper=1)
    out.to_csv("lag/summary.csv", index=False)
    print(out[["arm", "ref", "delta", "lo", "hi", "p", "holm"]].to_string(index=False))


if __name__ == "__main__":
    Path("lag").mkdir(exist_ok=True)
    rows = []
    for k in tr.TASKS:
        rows.extend(run(k))
    tr.write(Path("lag/results.csv"), rows)
    analyze()
