"""Paired Cart audit of post-failure actions. No changes to the B1 implementation."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch as t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train as tr
from analyze import inference

IDS = list(range(8100, 8124))
LANES = ("raw_fixed", "raw_dynamic", "masked_fixed", "masked_dynamic")


def choices(size):
    with (HERE.parent / "locked.csv").open(encoding="utf-8-sig") as f:
        locks = {x["algo"]: x for x in csv.DictReader(f) if x["task"] == "cart"}
    pairs = [[locks[a][k] for k in ("fixed", "dynamic")] for a in tr.ALG]
    assert pairs == [
        ["trajectory", "variance"],
        ["trajectory", "variance"],
        ["trajectory", "direction"],
    ]
    # Only the score-based fit is used in these arms. See DESIGN.md.
    codes = t.tensor(
        [[tr.ARMS.index(row[j % 2]) for j in range(4)] for row in pairs],
        device=tr.device,
    )
    return codes[:, None].expand(-1, size, -1).reshape(-1)


def initial(ids):
    return tuple(x[:, :, :4].contiguous() for x in tr.init(ids))


def active(z):
    # Pre-action features. Out-of-bounds positions are frozen by Cart.
    return (z[..., 1].abs() < 1) & (z[..., 3].abs() < 1)


def step(state, z, e, r, arm, it):
    live = active(z)
    raw = (t.arange(len(z), device=z.device) % 4 < 2)[:, None, None]
    keep = raw | live
    z0 = z.masked_fill(~keep[..., None], 0)
    e0 = e.masked_fill(~keep, 0)
    r0 = r.masked_fill(~keep, 0)
    adv, (_, variance, gate) = tr.critic(z0, e0, r0, arm)
    adv = adv.masked_fill(~keep, 0)
    post, kl = tr.update(state, z0, e0, adv, it)
    # Both raw and masked diagnostics use the same definition of live MSE and KL.
    n = live.sum((1, 2))
    mse = (adv.square() * live).sum((1, 2)) / n
    dw = (post[0] - state[0]).reshape(-1, tr.D, 1)
    shift = (z.flatten(1, 2) @ dw).reshape_as(e) / tr.SIG
    live_kl = 0.5 * (shift.square() * live).sum((1, 2)) / n
    score_term = (z0 * ((e0 / tr.SIG) * adv)[..., None]).sum(2)
    dead_term = (z0 * ((e0 / tr.SIG) * adv * (~live))[..., None]).sum(2)
    diag = t.stack(
        [
            r0.mean((1, 2)),
            1 - n / (tr.B * tr.H),
            mse,
            variance,
            gate,
            kl,
            live_kl,
            dead_term.square().sum(-1).mean(1),
            score_term.square().sum(-1).mean(1),
        ],
        -1,
    )
    return post, diag, adv


def check():
    ids = [8099]
    state = initial(ids)
    arm = choices(1)
    z, e, r = tr.rollout("cart", state[0], tr.random_panel("cart", ids, 0, tr.B, 0))
    live = active(z)
    assert (live == (r > 0)).all() and (~live).any()
    post, diag, adv = step(state, z, e, r, arm, 0)
    # Same pre-update policy, same real decisions, altered virtual action samples.
    alt, diag2, adv2 = step(state, z, t.where(live, e, 1.25 - e), r, arm, 0)
    for x, y in zip(post, alt):
        t.testing.assert_close(x[:, :, 2:], y[:, :, 2:], atol=0, rtol=0)
    masked = t.arange(len(z), device=z.device) % 4 >= 2
    t.testing.assert_close(diag[masked], diag2[masked], atol=0, rtol=0)
    t.testing.assert_close(adv[masked], adv2[masked], atol=0, rtol=0)
    assert (adv[masked][~live[masked]] == 0).all()
    assert (adv[~masked] - adv2[~masked]).abs().max() > 0
    original, _ = tr.critic(z, e, r, arm)
    ref, _ = tr.update(state, z, e, original, 0)
    for x, y in zip(post, ref):
        t.testing.assert_close(x[:, :, :2], y[:, :, :2], atol=0, rtol=0)
    print(
        "PASS: masked invariance to altered ghost actions, raw sensitivity, B1 identity",
        int((~live[0]).sum()),
        "padded slots per batch",
        flush=True,
    )


def summaries(values):
    rows = []
    for name, group in [("all", values)] + [
        (a, values[i : i + 1]) for i, a in enumerate(tr.ALG)
    ]:
        rf, rd, mf, md = group.astype(np.float64).mean(0).T
        contrasts = {
            "interaction": (md - mf) - (rd - rf),
            "raw_gap": rd - rf,
            "masked_gap": md - mf,
            "mask_fixed": mf - rf,
            "mask_dynamic": md - rd,
        }
        for label, d in contrasts.items():
            rows.append(dict(algo=name, contrast=label, **inference(d)))
    tr.write(HERE / "summary.csv", rows)
    for x in rows[:5]:
        print(x["contrast"], *[f"{x[k]:+.8f}" for k in ("delta", "lo", "hi", "p")])


def run():
    state = initial(IDS)
    arm = choices(len(IDS))
    logs = []
    mask_check = []
    for it in range(128):
        panel = tr.random_panel("cart", IDS, it, tr.B, 0)
        if it == 0:
            sim = tr.GraphRollout("cart", state[0], panel, False)
        z, e, r = sim(state[0], panel)
        mask_check.append((active(z) != (r > 0)).sum())
        state, diag, _ = step(state, z, e, r, arm, it)
        logs.append(diag.view(3, len(IDS), 4, -1))
    assert t.stack(mask_check).sum().item() == 0
    val = tr.rollout(
        "cart", state[0], tr.random_panel("cart", IDS, 128, 512, 1), False, False
    )
    trace = t.stack(logs).cpu().numpy()
    scores = t.stack(tr.stats(val), -1).cpu().numpy()
    assert np.isfinite(scores).all() and np.isfinite(trace).all()
    assert trace[:, :, :, 2:, 7].max() == 0 and trace[:, 2, :, :, 5].max() <= 0.01001
    np.save(HERE / "weights.npy", state[0].cpu().numpy())
    names = [
        "train",
        "padded",
        "live_mse",
        "variance",
        "gate",
        "kl",
        "live_kl",
        "dead_second",
        "full_second",
    ]
    rows = []
    curve = []
    for a, i, k in np.ndindex(3, len(IDS), 4):
        rec = dict(algo=tr.ALG[a], seed=IDS[i], arm=LANES[k])
        xs = trace[:, a, i, k]
        rows.append(
            dict(
                **rec,
                final=scores[a, i, k, 0],
                tail=scores[a, i, k, 1],
                **dict(zip(names, xs.mean(0))),
            )
        )
        for it, v in enumerate(xs.reshape(8, 16, -1).mean(1)):
            curve.append(dict(**rec, updates=(it + 1) * 16, **dict(zip(names, v))))
    tr.write(HERE / "results.csv", rows)
    tr.write(HERE / "curve.csv", curve)
    summaries(scores[..., 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="CPU invariance check only")
    args = parser.parse_args()
    if args.cpu:
        if not args.check_only:
            parser.error("--cpu requires --check-only")
        tr.device = "cpu"
        t.set_num_threads(1)
    assert tr.B == 128 and tr.H == 64
    check()
    if not args.check_only:
        run()
