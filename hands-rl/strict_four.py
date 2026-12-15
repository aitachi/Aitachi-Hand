"""Four-finger residual control with a load-bearing palm at every physics step."""

import json
import numpy as np
import gymnasium as gym
import mujoco
from four import ROOT, make, movement, BEST

OUT = ROOT / "contact"
BASE = np.array(json.loads((ROOT / "four_policy.json").read_text()))


def valid(push, cycles, work):
    return bool(min(push) >= 5 and min(cycles) >= 3 and min(work) > 1e-6)


class Task(gym.Env):
    def __init__(self, base=BASE, record=False):
        self.e = make()
        self.e.max_steps = 150
        self.base = base
        self.record = record
        self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (16,), dtype=np.float32)
        self.force = np.zeros(6)
        self.e.core.substep_observer = self.sample
        self.frames = 0
        self.episodes = 0
        self.wins = 0
        self.callback = None
        self.brakes = None

    def sample(self, m, d):
        load = 0.0
        for ix, (a, b) in enumerate(d.contact.geom):
            if (a == self.e.coin and b in self.e.palm) or (
                b == self.e.coin and a in self.e.palm
            ):
                mujoco.mj_contactForce(m, d, ix, self.force)
                load += self.force[0]
        self.low = min(self.low, load)
        self.lost += int(not load >= 0.001)
        self.peak = max(self.peak, -min(d.contact.dist, default=0) * 1000.0)
        if self.record:
            self.loads.append(float(load))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(1000000, 2000000))
        e = self.e
        e.params = (*self.base[:2], *BEST[2:])
        e.reset(seed=seed)
        self.seed_id = seed
        self.cyc = movement(self.base)
        self.push = np.zeros(4, int)
        self.work = np.zeros(4)
        self.cycles = np.zeros(4, int)
        self.hit = np.zeros(4, int)
        self.peak = e.core.max_penetration_mm()
        self.low = 1e6
        self.lost = self.air = self.total = self.last = self.drift = self.back = 0
        self.previous = np.zeros(6)
        self.logs = []
        self.loads = []
        self.sample(e.core.model, e.core.data)
        self.initial = float(self.low)
        return self.obs(), {}

    def obs(self):
        e = self.e
        loc = e._pose()[2]
        return np.clip(
            np.array(
                [
                    *(loc[:2] * 100),
                    *((loc - e.start) * 300),
                    -e.spin_acc / 6.283,
                    self.last,
                    e.step_count / 150,
                    *np.minimum(self.push / 5, 1),
                    *np.minimum(self.cycles / 3, 1),
                ],
                np.float32,
            ),
            -10,
            10,
        )

    def step(self, a):
        e = self.e
        c = e.core
        d = c.data
        m = c.model
        a = np.clip(a, -1, 1)
        if e.brake_at is None:
            self.cyc = movement(self.base)
            self.cyc[:, [2, 5, 8, 11]] += 0.009 * a[:4]
            self.cyc[:, [3, 6]] += 0.017 * a[4:]
        old = e.spin_acc
        before = self.lost
        prior = self.push.copy()
        reward = 0
        for _ in range(8):
            j = e.step_count if e.brake_at is None else e.brake_at
            q = self.cyc[j % 8].copy()
            if e.brake_at is not None:
                if self.brakes is None:
                    q[[2, 5, 8, 11]] -= 0.19
                else:
                    mode, cut, delay, offset = self.brakes[j % 8]
                    k = e.step_count - j
                    if k == 1:
                        self.frozen = c.commanded_target[4:].copy()
                    if mode == 1:
                        q = self.frozen.copy()
                    elif mode == 2:
                        q = c.hold_pose[4:].copy()
                    elif mode == 3:
                        q = self.cyc[(j + 1) % 8].copy()
                    q[[2, 11]] -= cut if k > max(delay, 0) else offset
                    q[[5, 8]] -= cut if k > max(-delay, 0) else offset
            u = np.zeros(16, np.float32)
            u[4:] = np.clip(
                2 * (q - c.hold_pose[4:]) / c.joint_span[4:] / e.residual_scale, -1, 1
            )
            prev = e.spin_acc
            _, _, done, tr, info = e.step(u)
            self.frames += 1
            da = prev - e.spin_acc
            self.back += max(0, -da)
            self.air += int(not e.supported)
            self.drift = max(self.drift, info["drift_mm"])
            self.peak = max(self.peak, info["max_penetration_mm"])
            tau = np.zeros(4)
            active = np.zeros(4, bool)
            for ix, co in enumerate(d.contact):
                g, h = co.geom
                if e.coin not in (g, h):
                    continue
                other = h if g == e.coin else g
                if other not in e.tips:
                    continue
                mujoco.mj_contactForce(m, d, ix, self.force)
                if self.force[0] < 0.001:
                    continue
                r = e.ids.index(other)
                active[r] = True
                force = (
                    co.frame.reshape(3, 3).T
                    @ self.force[:3]
                    * (1 if h == e.coin else -1)
                )
                offset = co.pos - c.object_position()
                tau[r] += offset[1] * force[0] - offset[0] * force[1]
            self.hit += active
            self.push += (tau > 1e-6) & (da > 1e-4)
            self.work += np.maximum(tau, 0) * max(da, 0)
            reward += 4 * da - 2 * max(0, -da) - 0.002 * info["drift_mm"]
            if self.record:
                self.logs.append(
                    dict(
                        frame=e.step_count,
                        deg=float(-np.degrees(e.spin_acc)),
                        delta=float(da),
                        contact=active.tolist(),
                        torque_Nm=tau.tolist(),
                        push=self.push.tolist(),
                        stable=e.still,
                        loads_N=self.loads[-10:],
                        vel=c.object_velocity().tolist(),
                    )
                )
            if self.callback:
                self.callback(e, active, tau, da, self.push.copy())
            if done or tr:
                break
        self.cycles += self.push > prior
        self.last = old - e.spin_acc
        reward += 0.18 * sum(
            np.minimum(5, self.push) - np.minimum(5, prior)
        ) - 0.04 * np.mean((a - self.previous) ** 2)
        reward -= (
            3 * (self.lost > before)
            + 0.12 * min(10, self.lost - before)
            + 0.3 * max(0, self.peak - 1.7)
        )
        self.previous = a.copy()
        if done or tr:
            self.sample(m, d)
            self.episodes += 1
            fingers = valid(self.push, self.cycles, self.work)
            ok = bool(
                info["is_success"]
                and fingers
                and self.lost == 0
                and self.air == 0
                and self.peak <= 2
            )
            reward += (
                (15 + (150 - e.step_count) * 0.06)
                if ok
                else -4 - 5 * int(done and not info["is_success"])
            )
            self.wins += int(ok)
            self.result = dict(
                seed=self.seed_id,
                initial_N=self.initial,
                ok=ok,
                steps=e.step_count,
                brake=e.brake_at,
                deg=float(-np.degrees(e.spin_acc)),
                still=e.still,
                settled=bool(info["is_success"]),
                fingers=fingers,
                lost=self.lost,
                air=self.air,
                min_N=float(self.low),
                peak_mm=float(self.peak),
                drift_mm=float(self.drift),
                reverse_deg=float(np.degrees(self.back)),
                push=self.push.tolist(),
                hit=self.hit.tolist(),
                cycles=self.cycles.tolist(),
                work_uJ=(self.work * 1e6).tolist(),
            )
            assert not d.qfrc_applied.any() and not d.xfrc_applied.any()
        self.total += reward
        return self.obs(), float(reward), done, tr, info


def rollout(task, seed, act):
    obs, _ = task.reset(seed=seed)
    while True:
        obs, _, done, tr, _ = task.step(act(obs))
        if done or tr:
            return task.result
