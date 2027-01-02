import time
from pathlib import Path
import torch as t
import numpy as np
import pandas as pd
from analyze import locked, inference
import train as tr

NAMES = ["longer", "early", "guarded", "late", "scale"]


def gather(x, pick):
    return x.gather(2, pick[: len(x), :, :, None].expand(-1, -1, -1, x.size(-1)))


def run(task, ids):
    tic = time.perf_counter()
    fixed = locked().query("task==@task").set_index("algo").fixed
    ref = t.tensor([tr.ARMS.index(fixed[a]) for a in tr.ALG], device="cuda")[
        :, None, None
    ].expand(-1, len(ids), 1)
    state = tuple(x[:, :, :5].contiguous() for x in tr.init(ids))
    arm = ref.expand(-1, -1, 5).reshape(-1)
    notes = []
    curve = []
    results = []
    weights = []
    for it in range(136):
        panel = tr.random_panel(task, ids, it, 128, 0)
        if it == 0:
            sim = tr.GraphRollout(task, state[0], panel, False)
        z, e, r = sim(state[0], panel)
        adv, _ = tr.critic(z, e, r, arm)
        ns, _ = tr.update(state, z, e, adv, it)
        curve.append(r.mean((1, 2)).view(3, len(ids), 5 if it < 128 else 1))
        if it < 16 or 112 <= it < 128:
            probes = tr.random_panel(task, ids, it, 8, 4)
            for j in [1, 2, 4] if it < 16 else [3]:

                def clones(x):
                    return x[:, :, j : j + 1].expand(-1, -1, 8, -1).contiguous()

                def copies(x):
                    x = x.view(3, len(ids), 5, -1)
                    return clones(x).view(-1, *shape)

                if j != 4:
                    ins = []
                    for var in (z, e, r):
                        shape = var.shape[1:]
                        ins.append(copies(var))
                    baseline, _ = tr.critic(
                        *ins, t.arange(8, device="cuda").repeat(3 * len(ids))
                    )
                    branch, _ = tr.update(
                        tuple(clones(v) for v in state), *ins[:2], baseline, it
                    )
                    ref_id = ref
                else:
                    frac = t.arange(1, 9, device="cuda")[None, None, :, None] / 8
                    base = clones(state[0])
                    branch = (
                        base + frac * (clones(ns[0]) - base),
                        clones(ns[1]),
                        clones(ns[2]),
                    )
                    ref_id = ref * 0 + 7
                vals = tr.rollout(task, branch[0], probes, False, False)
                delta = vals - gather(vals, ref_id)
                score = delta.mean(-1)
                if j == 2:
                    score = score - delta.std(-1) / 8**0.5
                pick = score.argmax(-1, keepdim=True)
                pick = t.where(score.amax(-1, keepdim=True) > 0, pick, ref_id)
                notes.append(
                    (it, j, t.cat([pick.float(), delta.mean(-1).gather(-1, pick)], -1))
                )
                for dst, src in zip(ns, branch):
                    dst[:, :, j : j + 1].copy_(gather(src, pick))
        state = ns
        if it in [127, 135]:
            panel = tr.random_panel(task, ids, 150, 512, 1)
            vals = tr.rollout(task, state[0], panel, False, False)
            vals = t.stack(tr.stats(vals), -1).cpu().numpy()
            model = state[0].cpu().numpy()
            if it == 127:
                weights.append(model)
            else:
                weights.append(model[:, :, :1])
            for a, s, j in np.ndindex(*vals.shape[:3]):
                if it == 135 and j > 0:
                    continue
                results.append(
                    dict(
                        task=task,
                        algo=tr.ALG[a],
                        seed=ids[s],
                        arm="short" if j == 0 and it == 127 else NAMES[j],
                        final=vals[a, s, j, 0],
                        tail=vals[a, s, j, 1],
                    )
                )
            if it == 127:
                # continue just the reference, charge all extra training samples
                state = tuple(x[:, :, :1].contiguous() for x in state)
                arm = ref.reshape(-1)
                sim = tr.GraphRollout(
                    task,
                    state[0],
                    panel=tr.random_panel(task, ids, it + 1, 128, 0),
                    shift=False,
                )
    print(
        task, time.perf_counter() - tic, t.cuda.max_memory_allocated() / 1e6, flush=True
    )
    history = []
    for k, (it, j, v) in enumerate(notes):
        for a, block in enumerate(v.cpu().numpy()):
            for seed, (p, gain) in zip(ids, block):
                history.append(
                    dict(
                        task=task,
                        algo=tr.ALG[a],
                        seed=seed,
                        arm=NAMES[j],
                        update=it + 1,
                        choice=int(p),
                        probe_gain=gain,
                    )
                )
    root = Path("probes")
    np.save(root / (task + "_weights.npy"), np.concatenate(weights, 2))
    np.save(root / (task + "_curve.npy"), t.stack(curve[:128]).cpu().numpy())
    np.save(root / (task + "_extra.npy"), t.stack(curve[128:]).cpu().numpy())
    return results, history


def analyze():
    df = pd.read_csv("probes/results.csv")
    tab = df.pivot(index=["task", "algo", "seed"], columns="arm", values="final")
    assert tab.shape == (216, 6) and not tab.isna().any().any()
    data = []
    for a, b in [(a, "longer") for a in NAMES[1:]] + [
        ("early", b) for b in ["scale", "late", "short"]
    ]:
        stats = inference((tab[a] - tab[b]).groupby("seed").mean())
        data.append(dict(arm=a, reference=b, **stats))
    out = pd.DataFrame(data)
    p = out.p[:4].sort_values()
    out["holm"] = (p * np.arange(4, 0, -1)).cummax().clip(upper=1)
    out.to_csv("probes/summary.csv", index=False)
    print(
        out[["arm", "reference", "delta", "lo", "hi", "p", "holm"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    Path("probes").mkdir(exist_ok=True)
    rows = []
    log = []
    for k in tr.TASKS:
        data, notes = run(k, list(range(5100, 5124)))
        rows += data
        log += notes
    tr.write(Path("probes/results.csv"), rows)
    tr.write(Path("probes/picks.csv"), log)
    analyze()
