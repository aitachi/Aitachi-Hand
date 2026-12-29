"""One post-lock veto audit: same motors, fresh starts only. No further motor fit."""

from pathlib import Path

import numpy as np

from decision import decide, labels, write
from report import ci, locked, masks, transfer


def groups(d):
    m, z, x, v = d["state"].transpose(2, 0, 1)
    idx = d["method"][:, None] * 3 + np.digitize(x * x + 0.18 * v * v, [0.003, 0.03])
    idx = idx * 2 + ((abs(m) < 0.09) & (abs(z) < 0.16))
    return idx[:, None, :] * 4 + np.arange(4)[None, :, None]


def prepare():
    d = transfer()
    _, c, t = locked()
    allowed = decide(d, c, t)[0]
    idx = groups(d)
    g, b = labels(d)
    records = []
    for k in np.unique(idx[allowed]):
        selected = (idx == k) & allowed
        supported = True
        worst = -1.0
        for event in (99, 11, 18):
            v = g[selected & (d["when"] == event)[:, None, :]]
            if len(v) < 32:
                supported = False
            elif len(v):
                worst = max(worst, v.mean() + v.std() / np.sqrt(len(v)))
        ok = supported and worst < 0.01 and b[selected].max() <= 0
        records.append(
            {
                "cell": k,
                "n": selected.sum(),
                "support": int(supported),
                "worst": worst,
                "harm": int((b[selected] > 0).sum()),
                "keep": int(ok),
            }
        )
    assert not Path("veto.csv").exists()
    write("veto.csv", records)


def fresh(offset=373000):
    import torch
    from servo import paired

    from decision import R, read

    torch.set_default_device("cuda")
    collected = []
    for j in range(1, 25):
        old = read(R / f"hold{j}.npz")
        torch.manual_seed(offset + j)
        q = paired(torch.tensor(old["task"]), torch.tensor(old["w"]), 768)
        collected.append(
            {
                **{k: v.cpu().numpy() for k, v in q.items()},
                **{k: old[k] for k in ("method", "w", "task")},
            }
        )
    return {k: np.concatenate([a[k] for a in collected]) for k in collected[0]}


def evaluate(central=False):
    import csv

    with open("veto.csv") as f:
        allowed = [int(r["cell"]) for r in csv.DictReader(f) if int(r["keep"])]
    _, c, t = locked()
    offset = 473000 if central else 373000
    d = fresh(offset)
    base = decide(d, c, t)[0]
    skip = base & np.isin(groups(d), allowed)
    g, b = labels(d)
    if central:
        m, z, x, v = d["state"].transpose(2, 0, 1)
        near = (abs(m) < 0.05) & (abs(z) < 0.09) & (x * x + 0.18 * v * v < 0.001)
        skip = base & near[:, None, :] & (np.arange(4)[None, :, None] == 3)
    rows = []
    seeds = []
    for name, mask in masks(d):
        if mask.ndim == 1:
            mask = mask[:, None]
        mask = np.broadcast_to(mask[:, None, :], skip.shape)
        n = mask.reshape(24, -1).sum(-1)
        if n.min() == 0:
            continue
        for label, sel in [("locked", base), ("veto", skip)]:
            a = sel & mask
            r = {
                "group": name,
                "design": label,
                "n": n.sum(),
                "skip": a.sum() / n.sum(),
                "harm": int((a & (b > 0)).sum()),
                "rescue": int((a & (b < 0)).sum()),
            }
            for k, v in [("net", 0.01 - g), ("success", -b)]:
                x = (a * v).reshape(24, -1).sum(-1) / n
                r[k], r[k + "_lo"], r[k + "_hi"] = ci(x)
                seeds.extend(
                    {
                        "group": name,
                        "design": label,
                        "metric": k,
                        "seed": offset + 1 + i,
                        "value": y,
                    }
                    for i, y in enumerate(x)
                )
            rows.append(r)
    name = "central" if central else "reserve"
    write(name + ".csv", rows)
    write(name + "_seeds.csv", seeds)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "prepare":
        prepare()
    else:
        evaluate(sys.argv[1] == "central")
