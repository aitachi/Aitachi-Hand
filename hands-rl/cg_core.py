"""Selection, conditional residual projection and blind evaluation. No test-time pose tuning."""

import numpy as np

from cg import OUT, POSES, TEST, TRAIN, Engine, read

SEEDS = (11, 22, 33, 44, 55, 66, 77, 88, 99, 110)
FRICTION = ((1.2, 0.002), (1.2, 0.0015), (1.1, 0.002), (1.0, 0.002), (1.2, 0.003))


def feasible(r):
    return (
        r["clear"]
        and r["min_pairs"] >= 2
        and r["peak"] < 6
        and r["steps"] == 4060
        and not r["other"]
    )


def quality(r):
    return float(r["ok"]) + 0.25 * feasible(r) * max(0, 1 - abs(r["spin"] - 365) / 20)


def space():
    table = []
    for p, xyz in enumerate(POSES):
        data = [read(OUT / f"scan_{d}_{p}.json") for d in TRAIN]
        rows = [r for a in data for r in a["rows"]]
        slack = min(a["slack"] for a in data)
        safe = sum(map(feasible, rows))
        table.append(
            {
                "p": p,
                "xyz": xyz,
                "slack": slack,
                "safe": safe,
                "passed": sum(r["ok"] for r in rows),
                "eligible": slack > 0.02 and safe >= 6,
                "score": sum(map(quality, rows)),
            }
        )
    return sorted(table, key=lambda t: (t["eligible"], t["score"]), reverse=True)


def shortlist():
    return list(dict.fromkeys([t["p"] for t in space() if t["eligible"]][:3] + [1]))


def cases(split):
    if split == "dev":
        return [(d, j, 520000 + 10 * d + j) for d in TRAIN for j in (0, 1, 2)]
    assert split in ("test", "confirm")
    start = 610000 if split == "test" else 720000
    return [
        (d, j, start + d * 100 + j * 10 + i)
        for d in TRAIN + TEST
        for j in range(5)
        for i in range(3)
    ]


class Bank:
    def __init__(self):
        self.pool = {}

    def reset(self, case, p):
        d, j, seed = case
        if d not in self.pool:
            self.pool[d] = Engine(d, p)
        e = self.e = self.pool[d]
        e.configure(p, *FRICTION[j])
        self.stage = "grasp"
        self.guard = 0
        self.o = e.reset(seed, jitter=0.00065, error=0.00018)
        return self.obs()

    def obs(self):
        e = self.e
        return np.r_[
            self.o,
            np.array(
                [
                    (e.diameter - 28) / 3,
                    (e.mu - 1.1) * 10,
                    (e.rho - 0.002) * 1000,
                    *np.divide(POSES[e.pose], [5, 3, 2]),
                ],
                np.float32,
            ),
        ].astype(np.float32)

    def step(self, u, mode="full", terminal=True):
        e = self.e
        action = np.clip(u, -1, 1).astype(float)
        active = mode not in ("raw", "zero", "fixed")
        before = e.i
        if active:
            # Scale by lagged contact reserve, then constrain launch and braking.
            last = e.x[e.i - 180 : e.i, 29:32]
            reserve = np.sort(last, axis=1)[:, 1].min()
            if mode != "phase":
                trust = np.clip(reserve / 0.35, 0.25, 1.0)
                action *= np.array([trust, 1.0, trust])
                action[2] -= 0.65 * np.clip(self.o[2], -1, 1)
                action[0] -= 0.35 * np.clip(self.o[1], -1, 1)
            if mode != "dynamic":
                if e.turn == 0:
                    action = np.clip(action, -0.35, 0.35)
                if e.turn >= 18:
                    action = np.clip(action, -0.50, 0.50)
                    action[2] = min(action[2], max(0.0, -0.5 * self.o[2]))
                if self.o[1] < -1:
                    action[0] = max(action[0], 0.0)
                if reserve < 0.12:
                    action[1] = max(action[1], 0.0)
            action = np.clip(action, -1, 1)
        self.o, r, done = e.step(action)
        self.stage = "hold" if done else ("brake" if e.turn >= 18 else "turn")
        window = e.x[before : e.i]
        unsafe = ((window[:, 29:32] > 0.001).sum(1) < 2).any() or window[
            :, 29:32
        ].max() >= 6
        self.guard += int(unsafe)
        if done and not terminal:
            v = e.result
            r += min(3.0, v["speed"] / 0.1 + v["slip"] / 0.003)
        if active and mode != "dynamic" and unsafe:
            r -= 1.0
        return self.obs(), float(r), done, action

    def run(self, case, p, policy=None, mode="full", record=None):
        obs = self.reset(case, p)
        e = self.e
        actions = []
        for _ in range(20):
            a = policy(obs) if policy else np.zeros(3)
            obs, _, done, u = self.step(a, mode)
            actions.append(u)
            if done:
                break
        if record is not None:
            np.savez_compressed(record, x=e.x[: e.i], actions=actions)
        return dict(case=case, p=p, guard=self.guard, **e.result)


def actor(path):
    with np.load(path) as z:
        a, b, c, d, e, h = z.values()

    def act(x):
        return np.clip(e @ np.tanh(c @ np.tanh(a @ x + b) + d) + h, -1, 1)

    return act


def rank(bank, pi, mode):
    scores = []
    for p in shortlist():
        rows = [bank.run(c, p, pi, mode) for c in cases("dev")]
        scores.append({"p": p, "value": sum(map(quality, rows)), "rows": rows})
    return max(scores, key=lambda v: v["value"])["p"], scores
