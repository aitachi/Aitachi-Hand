"""Run from decision. One paired simulation study, no scheduler."""

import sys, json, csv, time
from pathlib import Path
import torch as t

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from solver import choose, arms, draw
from world import TASKS, transition, features

cfg = json.loads((out.parent / "r20.json").read_text(encoding="utf8"))
names = TASKS + ["tracking", "storage"]


def step(task, x, v, a, w):
    if task == "tracking":
        # x is tracking error, v target velocity
        u = 0.72 * v + 0.2 * w
        y = x + 0.23 * a - 0.36 * v
        cost = y.square() + 0.12 * (a * v < 0).float()
    elif task == "storage":
        # two bids; price process v is exogenous
        u = 0.83 * v + 0.18 * w
        y = 0.98 * x - 0.25 * a
        cost = 0.14 * y.square() + 0.55 * (y.abs() - 0.9).relu() - 0.23 * a * v
    else:
        return transition(task, x, v, a, w)
    return y.clamp(-1.5, 1.5), u.clamp(-1.5, 1.5), -cost


def fit(task, seeds, n):
    data = draw(seeds, n, 12, "cuda")
    W = None
    policies = []
    for j in reversed(range(12)):
        s = data[:, j]
        x, v = s[..., 0].erf(), s[..., 1].erf()
        a = t.where(s[..., 2] > 0, 1.0, -1.0)
        u, q, r = step(task, x, v, a, s[..., 3:] if task == "sense" else s[..., 3])
        y = r[..., None]
        if W is not None:
            xp = features(u, q)
            y = y + 0.97 * (xp @ W[:, :16] + (xp @ W[:, 16:]).abs())
        W, p, _ = choose(features(x, v), a[..., None], y, cfg)
        policies.append(
            p[:, :, [arms.index(k) for k in ["small", "medium", "rich", "mse", "veto"]]]
        )
    return t.stack(policies[::-1])


def rollout(task, seeds, policy, n, offset, delay=False, controls=False):
    e = draw([i + offset for i in seeds], n, 12, "cuda")
    x = e[:, 0, :, 0:1].erf().expand(-1, -1, policy.shape[-1] + 3 * controls)
    v = e[:, 0, :, 1:2].erf().expand_as(x)
    prev = -t.ones_like(x)
    score = 0
    count = 0
    acts = []
    for j, p in enumerate(policy):
        k = p.shape[-1]
        g = (features(x[:, :, :k], v[:, :, :k]) * p[:, None].transpose(-1, -2)).sum(-1)
        a = t.where(g > 0, 1.0, -1.0)
        if controls:
            a = t.cat(
                [
                    a,
                    -t.ones_like(x[:, :, -1:]),
                    t.ones_like(x[:, :, -1:]),
                    t.where(
                        0.96 * (0.07 + 0.26 * v[:, :, -1:].abs()).square() > 0.04,
                        1.0,
                        -1.0,
                    ),
                ],
                2,
            )
        acts.append(a)
        noise = e[:, j, :, None, 3:] if task == "sense" else e[:, j, :, 3:4]
        if delay:
            assert task == "sense"
            x, v, base = transition(task, x, v, prev, noise, fee=0.0)
            r = base - 0.04 * (a > 0).float()
        else:
            x, v, r = step(task, x, v, a, noise)
        score = score + 0.97**j * r
        count = count + (a > 0).float()
        prev = a
    assert t.isfinite(score).all()
    return (
        score.mean(1),
        score.topk((n + 9) // 10, dim=1, largest=False).values.mean(1),
        count.mean(1),
        t.stack(acts, 1),
    )


def pick(val, ix):
    ids = t.tensor(ix, device=val.device)
    return ids[val[:, ids].argmax(1)]


def study(task, seeds):
    low = fit(task, seeds, 6144)
    val = rollout(task, seeds, low, 512, 1000000)[0]
    m = pick(val, [0, 1, 2, 3])
    v = pick(val, [0, 1, 2, 4])
    high = fit(task, [i + 3000000 for i in seeds], 8192)
    # Low and high both include the complete fixed grid for descriptive checks.
    policy = t.cat([low, high], -1)
    ii = t.arange(len(seeds), device="cuda")
    table = []
    for lag in range(1 + (task == "sense")):
        ret, tail, count, acts = rollout(
            task, seeds, policy, 2048, 2000000, bool(lag), task == "sense"
        )

        def disagreement(a, b):
            return (acts[ii, :, :, a] != acts[ii, :, :, b]).float().mean((1, 2))

        delta = t.stack([disagreement(m, v), disagreement(8, 9)], 1)
        # Extract only after choices are fixed. Pad missing controls in other environments.
        cols = [val, m[:, None], v[:, None], delta]
        for z in [ret, tail, count]:
            if task != "sense":
                z = t.nn.functional.pad(z, (0, 3))
            cols.extend([z, z[ii, m, None], z[ii, v, None]])
        arr = t.cat(cols, 1).double().cpu().tolist()
        for i, row in enumerate(arr):
            table.append([task, seeds[i], lag, *row])
    return table


if __name__ == "__main__":
    start = time.time()
    arms2 = "small medium rich mse veto".split()
    header = (
        ["task", "seed", "delay"]
        + ["val_" + k for k in arms2]
        + ["pick_mse", "pick_veto", "flip_menu", "flip_direct"]
    )
    for field in ["net", "tail", "orders"]:
        header += [
            field + "_" + key
            for key in arms2
            + ["full_" + k for k in arms2]
            + ["never", "always", "threshold", "menu_mse", "menu_veto"]
        ]
    with (out / "blocks.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for j, task in enumerate(names):
            for b in range(0, 128, 32):
                data = study(task, [73000000 + 1000 * j + i for i in range(b, b + 32)])
                for row in data:
                    assert len(row) == len(header)
                    if task != "sense":
                        for index, key in enumerate(header):
                            if key.endswith(("_never", "_always", "_threshold")):
                                row[index] = ""
                    writer.writerow(row)
                f.flush()
            print(task, round(time.time() - start, 2), flush=True)
