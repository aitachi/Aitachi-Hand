"""B19 事后诊断。用 B14 确证种子逐批重放两个源任务，禁止反馈到训练。

仅在 score 路径的第 2、16、64、128 次更新观察一阶 Adam 映射。
对同一个旧策略、同一批数据和同一 Critic 的真实输入梯度，计算实现的
更新对梯度的对角导数，与训练前由历史矩预测的导数比较。PPO 只取本批
第一个子步。归一化后比较的是每折样本权重，不是原始参数 Jacobian 误差。
以 score 原权重、预测、半周期坐标移位、预测的收缩版分别对照实现权重。
每折先求样本权重均方根距离，再对两折等权平均，最终按种子整块汇总。
该目标读取了当前动作和回报，不能用于拟合、选型、调参或因果推断。
权重误差变小不保证策略收益提高。这是同源轨迹重放，没有新增统计样本。

在 paper_b 下运行 python -B metric_check.py --cpu-smoke 进行纯内存自检。
python -B metric_check.py 做 GPU 原批量重放，CSV 只写入 metric/。
folds.csv 逐折记录，seeds.csv 为种子均值，summary.csv 包含总体、按任务、
算法与时间分层的均值、相对原始分数的差及种子块区间，replay.csv 校验终态。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t

import neural as n

TIMES = (2, 16, 64, 128)
METHODS = ("score", "forecast", "shrink", "permuted")
RADIUS = 0.015
DEVICE = n.DEVICE


def realized(m, v, g, steps):
    # The omitted positive common factor cancels under q normalization.
    a = 0.9 * m + 0.1 * g
    b = (0.999 * v + 0.001 * g.square()).sqrt().clamp_min(1e-20)
    c = b + 1e-6 * (1 - 0.999 ** (steps + 1)) ** 0.5
    return 0.1 / c - 0.001 * g * a / (b * c.square())


def qnorm(d):
    q = d.square()
    return (q / q.mean(-1, keepdim=True).clamp_min(1e-15)).clamp(0.05, 20)


def measure(state, x, e, h, adv, it):
    # Actual first gradient, same exact batch shape and order as neural.actor.
    g = n.backward(state[0], x, h, e * adv / n.SIG)
    sl = slice(n.ARMS.index("score"), None, len(n.ARMS))
    w, m, v = (a[sl] for a in state)
    x, e, h, g = (a[sl] for a in (x, e, h, g))
    half = len(w) // 2
    df = t.cat(
        [n.forecast(m[:half], v[:half], 4 * it), n.forecast(m[half:], v[half:], it)]
    )
    dr = t.cat(
        [
            realized(m[:half], v[:half], g[:half], 4 * it),
            realized(m[half:], v[half:], g[half:], it),
        ]
    )
    forecast = qnorm(df)
    actual = qnorm(dr)

    def project(metric):
        weight = n.scores(w, x, h, e, metric).view(len(w), 2, -1)
        return weight / weight.mean(-1, keepdim=True).clamp_min(1e-15)

    def rms(d):
        return d.square().mean(-1).sqrt()

    score = project(t.ones_like(forecast))
    p = project(forecast)
    truth = project(actual)
    alpha = (RADIUS / rms(p - score).clamp_min(1e-9)).clamp(max=1)
    shrink = score + alpha[..., None] * (p - score)
    permuted = project(forecast.roll(forecast.size(1) // 2, 1))
    dist = t.stack([rms(a - truth) for a in (score, p, shrink, permuted)], -1)
    return dist, (score, p, shrink, permuted)


def smoke():
    n.DEVICE = "cpu"
    t.set_num_threads(1)
    t.manual_seed(11018)
    # Compare a realized rather than a forecast gradient to autodiff.
    for it in (1, 4, 127, 508):
        w = t.randn(4, 288, dtype=t.float64)
        m = t.randn_like(w) * 0.002
        v = t.rand_like(w) * 0.006
        g = t.randn_like(w).requires_grad_()
        jac = t.autograd.grad(n.adam(w, m, v, g, it + 1, 1.0)[0].sum(), g)[0]
        factor = (1 - 0.999 ** (it + 1)) ** 0.5 / (1 - 0.9 ** (it + 1))
        t.testing.assert_close(
            jac, factor * realized(m, v, g, it), rtol=1e-10, atol=1e-10
        )
    ids = [9300]
    for task in n.TASKS[:2]:
        a, c = n.initialize(ids)
        arms = t.arange(len(n.ARMS)).repeat(2)
        for it in range(2):
            x, e, r = n.simulate(task, a[0], n.panel(task, ids, it, n.B))
            h, _ = n.forward(a[0], x)
            wt, _, _ = n.weighted(*a, x, e, h, arms, it, RADIUS)
            c, adv = n.critic(c, x, r, wt, it)
            if it:
                errors, projected = measure(a, x, e, h, adv, it)
                assert errors.shape == (2, 2, 4) and t.isfinite(errors).all()
                for col, kind in enumerate(("score", "adam", "shrink", "permuted")):
                    fake = t.full_like(arms, n.ARMS.index(kind))
                    ref = n.weighted(*a, x, e, h, fake, it, RADIUS)[0].view(
                        len(x), 2, -1
                    )
                    t.testing.assert_close(
                        projected[col], ref[arms == 1], atol=1e-6, rtol=1e-5
                    )
            a, _ = n.actor(a, x, e, h, adv, it)
    print(
        "PASS CPU: realized Jacobian, score-path metrics, both tasks and both optimizers"
    )


def replay(task):
    ids = list(range(9300, 9324))
    a, c = n.initialize(ids)
    arm = t.arange(len(n.ARMS), device=DEVICE).repeat(2 * len(ids))
    logs = []
    for it in range(n.ITER):
        p = n.panel(task, ids, it, n.B)
        if it == 0:
            sim = n.Graph(task, a[0], p)
        x, e, r = sim(a[0], p)
        h, _ = n.forward(a[0], x)
        wt, _, _ = n.weighted(*a, x, e, h, arm, it, RADIUS)
        c, adv = n.critic(c, x, r, wt, it)
        if it + 1 in TIMES:
            distances, _weights = measure(a, x, e, h, adv, it)
            logs.append(distances)
        a, _ = n.actor(a, x, e, h, adv, it)
    current = a[0].view(2, len(ids), len(n.ARMS), -1).cpu().numpy()
    ref = np.load(n.ROOT / "confirm" / (task + "_actor.npy"))
    assert current.shape == ref.shape and current.dtype == ref.dtype
    err = float(abs(current - ref).max())
    exact = current.tobytes() == ref.tobytes()
    print(task, "full-panel bitwise", exact, "max error", err, flush=True)
    assert exact, "Checkpoint differs. Investigate before publishing diagnostics."
    values = t.stack(logs).view(len(TIMES), 2, len(ids), 2, len(METHODS)).cpu().numpy()
    assert np.isfinite(values).all()
    rows = []
    for idx, j, s, fold in np.ndindex(*values.shape[:-1]):
        rows.append(
            dict(
                task=task,
                algo=n.ALG[j],
                seed=ids[s],
                update=TIMES[idx],
                fold=fold,
                **dict(zip(METHODS, values[idx, j, s, fold].astype(float))),
            )
        )
    return rows, dict(task=task, n_seed=len(ids), bitwise=exact, max_error=err)


def summaries(df):
    draws = np.random.default_rng(761).integers(0, 24, (50000, 24))
    pieces = [("all", "all", df)]
    for k in ["task", "algo", "update"]:
        pieces.extend((k, v, part) for v, part in df.groupby(k))
    rows = []
    for field, level, part in pieces:
        x = part.groupby("seed")[list(METHODS)].mean()
        assert list(x.index) == list(range(9300, 9324))
        for key in METHODS:
            delta = (x[key] - x.score).to_numpy()
            lo, hi = np.quantile(delta[draws].mean(1), [0.025, 0.975])
            rows.append(
                dict(
                    group=field,
                    level=level,
                    method=key,
                    mean_rms=x[key].mean(),
                    vs_score=delta.mean(),
                    lo=lo,
                    hi=hi,
                    lower_seeds=(delta < 0).sum(),
                )
            )
    return pd.DataFrame(rows)


def main():
    assert n.STAGES["confirm"] == (9300, 24) and n.ITER == 128
    assert n.ALG == ["ppo", "a2c"] and n.ARMS == [
        "mse",
        "score",
        "adam",
        "shrink",
        "permuted",
    ]
    rows = []
    checks = []
    for task in n.TASKS[:2]:
        part, check = replay(task)
        rows.extend(part)
        checks.append(check)
    frame = pd.DataFrame(rows)
    assert (
        len(frame) == 768
        and not frame.duplicated(["task", "algo", "seed", "update", "fold"]).any()
    )
    stats = summaries(frame)
    dest = Path("metric")
    dest.mkdir(exist_ok=True)
    frame.to_csv(dest / "folds.csv", index=False)
    frame.groupby("seed")[list(METHODS)].mean().to_csv(dest / "seeds.csv")
    stats.to_csv(dest / "summary.csv", index=False)
    pd.DataFrame(checks).to_csv(dest / "replay.csv", index=False)
    print(stats.head(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-smoke", action="store_true")
    if ap.parse_args().cpu_smoke:
        smoke()
    else:
        main()
