"""Finite-horizon fitted policy from complete paired simulator branches."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from data import PRICE, B, F, H, subset

NAMES = [
    "pilot threshold",
    "ridge",
    "controller features",
    "nonlinear hinges",
    "paired regression",
    "bounded contrasts",
    "strong ridge",
    "Newton CE",
    "damped Newton CE",
    "prior risk",
    "prior veto",
    "disagreement",
    "twin critics",
    "cross-fit backup",
    "entropy backup",
    "KL to fresh",
    "multi-clip",
    "maximin contrasts",
    "stale veto",
    "combined",
]


def features(d, j, r):
    z0, z1 = d["z"].T
    z = (z0 if j < 0 else z1) / 0.2
    cols = [np.ones(len(z)), z, abs(z)]
    if j >= 0:
        cols.extend([z0 / 0.2, abs(z - z0 / 0.2)])
        if j >= 2:
            m, sd = d["first"].T / 0.2
            cols.extend([m, sd, abs(z - m)])
    if r >= 3:
        cols.append(d["x"])
        if j >= 0:
            u, v = d["mid"][:, j].T
            cols.extend([u, np.log1p(v)])
    if r >= 4:
        cols.extend(
            [
                np.maximum(z - 0.5, 0),
                np.minimum(z + 0.5, 0),
                z**2,
                abs(z - 0.6),
                z * cols[-1],
            ]
        )
        if j >= 2:
            cols.append(m * z)
    lim = 1.5 if r in (17, 20) else 5.0
    return np.stack(cols, axis=1).clip(-lim, lim)


def logistic(x, y, penalty, damped):
    # L2-penalized Bernoulli cross-entropy; solve the Newton normal equations.
    reg = penalty * np.eye(x.shape[1])
    reg[0, 0] = 0.2
    w = np.zeros(x.shape[1])

    def obj(u):
        a = x @ u
        return (np.logaddexp(0, a) - y * a).sum() + 0.5 * u @ reg @ u

    for _ in range(12):
        p = expit(x @ w)
        g = x.T @ (p - y) + reg @ w
        dx = np.linalg.solve(x.T @ ((p * (1 - p))[:, None] * x) + reg, g)
        if np.linalg.norm(dx) < 1e-7:
            break
        step = 1.0
        if damped:
            base = obj(w)
            while step > 1 / 128 and obj(w - step * dx) > base - 1e-4 * step * g @ dx:
                step *= 0.5
        w -= step * dx
    return w


def model(d, j, r, success, charge, keep):
    x = features(d, j, r)
    reg = 80 if r in (7, 9, 20) else 10

    def fit(mask):
        a = x[mask]
        y = success[mask]
        c = charge[mask]
        assert len(a) > 0
        if r in (8, 9):
            b = np.stack([logistic(a, v, reg / 10, r == 9) for v in y.T], 1)
            cost = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * 1e-3, a.T @ c)
            return b, cost
        v = y - c
        if r >= 5:
            v = v - v[:, 2:3]
        if r in (6, 17, 20):
            v = v.clip(-0.65, 0.65)
        L = reg * np.eye(a.shape[1])
        L[0, 0] = 0.02
        return np.linalg.solve(a.T @ a + L, a.T @ v)

    if r == 13:
        # independent training-seed blocks, not two random rows of the same trajectory
        group = d["seed"] == np.min(d["seed"])
        return [fit(keep & group), fit(keep & ~group)]
    if r in (12, 18):
        return [fit(keep & (d["task"] == t)) for t in np.unique(d["task"])]
    return fit(keep)


def utilities(m, d, j, r):
    x = features(d, j, r)
    if r in (8, 9):
        return expit(x @ m[0]) - x @ m[1]
    if isinstance(m, list):
        q = np.stack([x @ w for w in m])
        if r == 12:
            v = q.mean(0)
            v[:, 2] += 0.4 * q.std(0).mean(1)
        else:
            v = q.min(0)
    else:
        v = x @ m
    if r in (6, 17, 20):
        v = v.clip(-0.18, 0.18)
    z = d["z"][:, int(j >= 0)]
    # Conservative lower sign check for the assumed positive correction.
    if r == 10:
        v[:, 0] -= 0.08 * expit(-z / 0.10)
    if r in (11, 19, 20):
        v[z < 0.14, 0] = -5
    if j >= 2 and r in (19, 20):
        conflict = (z * d["first"][:, 0] < 0) | (abs(z - d["first"][:, 0]) > 0.22)
        v[conflict, 4:] = -5
    if r in (16, 20):
        # mode of the KL-regularized discrete solution pi ~ ref exp(Q/tau)
        ref = np.full(v.shape[1], 0.3 / (v.shape[1] - 1))
        ref[2] = 0.7
        v += 0.006 * np.log(ref)
    return v


def second(d, j, r, cost):
    idx = F[j]
    alive = d["h"][:, idx[0]] > 8
    fee = np.array([a in "MDF" for a in B[j]]) * cost
    cash = np.broadcast_to(fee, (len(alive), len(idx)))
    return model(d, j, r, d["y"][:, idx], cash, alive)


@dataclass
class Rule:
    r: int
    first: object
    tail: list
    price: float


def train(d, r, price=PRICE):
    if r == 1:
        return Rule(r, None, [], price)
    tail = []
    targets = []
    fees = []
    for j, idx in enumerate(F):
        m = second(d, j, r, price)
        tail.append(m)
        q = utilities(m, d, j, r)
        if r in (14, 20):
            for seed in np.unique(d["seed"]):
                sel = d["seed"] == seed
                inner = second(subset(d, ~sel), j, r, price)
                q[sel] = utilities(inner, subset(d, sel), j, r)
        alive = d["h"][:, idx[0]] > 8
        weight = softmax(q / 0.012, 1) if r == 15 else np.eye(len(idx))[q.argmax(1)]
        y = (weight * d["y"][:, idx]).sum(1)
        purchase = np.array([a in "MDF" for a in B[j]])
        future = H + price * (weight @ purchase)
        targets.append(y)
        fees.append(price * (j >= 2) + alive * future)
    first = model(
        d,
        -1,
        r,
        np.stack(targets, 1),
        np.stack(fees, 1),
        np.ones(len(targets[0]), bool),
    )
    return Rule(r, first, tail, price)


def decide(rule, d):
    # This method has no access to outcomes, lengths, true disturbance or seed.
    def threshold(z):
        return np.where(z > 0.14, 0, np.where(abs(z) < 0.035, 1, 2))

    if rule.r == 1:
        first = threshold(d["z"][:, 0])
    else:
        first = utilities(rule.first, d, -1, rule.r).argmax(1)
    actions = np.empty(len(first), int)
    for j, idx in enumerate(F):
        sel = first == j
        if not sel.any():
            continue
        if rule.r == 1:
            pred = threshold(d["z"][sel, 1])
        else:
            pred = utilities(rule.tail[j], subset(d, sel), j, rule.r).argmax(1)
        actions[sel] = idx[pred]
    return actions


def inputs(d):
    return {k: d[k] for k in ["z", "first", "mid", "x"]}
