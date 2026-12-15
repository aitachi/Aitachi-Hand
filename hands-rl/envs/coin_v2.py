"""Palm-relative, contact-checked 360-degree coin roll. V1 remains reproducible."""

import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from .coin_task import AitachiCoinEnv
from .obj_common import _quat_mul

# CEM generation 14 with placement selected on seeds 0..31. Distances in mm, angles in rad, period in control frames.
BEST = (
    -7.0,
    -4.5,
    0.0486143,
    -0.0587420,
    3.445609,
    3.436376,
    0.270451,
    0.317226,
    0.141571,
    11,
    0.576972,
    0.238586,
)
ASSETS = Path(__file__).resolve().parents[1] / "coin_v2"


def stroke(frame, params=BEST, brake=False):
    """Middle and ring finger abduction, MCP and PIP targets."""
    _, _, am, ar, mm, rr, bm, br, lift, period, end, span = params
    t = (frame % int(period)) / int(period)
    u = (t - 0.10) / (end - 0.10) if t < end else 1 - (t - end - 0.05) / (0.95 - end)
    u = min(max(u, 0.0), 1.0) - 0.5
    release = lift if t >= end or brake else 0.0
    a, b = 1.66 + span * u, 1.66 - span * u
    return np.array(
        [am + bm * u, a, mm - a - release, ar + br * u, b, rr - b - release]
    )


def controller(env, params=BEST):
    """A position policy. No access to object forces, pose writes or simulation stepping."""
    c = env.core
    target = c.hold_pose.copy()
    if env.brake_at is None:
        target[7:13] = stroke(env.step_count, params)
    else:
        target[7:13] = stroke(env.brake_at, params, brake=True)
    return np.clip(
        2 * (target - c.hold_pose) / c.joint_span / env.residual_scale, -1, 1
    ).astype(np.float32)


class AitachiCoinV2(AitachiCoinEnv):
    def __init__(
        self,
        *,
        palm_mu=0.20,
        tip_mu=1.25,
        jitter=1.0,
        goal_deg=360,
        params=BEST,
        model_path=None,
        targets_path=None,
    ):
        if tuple(map(int, mujoco.__version__.split(".")[:2])) < (3, 17):
            raise RuntimeError(
                "Coin V2 requires the tested multi-contact solver: install mujoco==3.17.0"
            )
        super().__init__(
            model_path=str(
                model_path or ASSETS.parent / "assets/orca_v2/scene_coin_v2.xml"
            ),
            targets_path=targets_path or ASSETS / "gesture_targets.json",
            residual_scale=0.85,
        )
        if not (0 < goal_deg <= 360 and 0 < palm_mu and 0 < tip_mu and jitter >= 0):
            raise ValueError("Invalid coin task parameters")
        self.params = params
        self.jitter = jitter
        self.success_rad = math.radians(goal_deg)
        c = self.core
        m = c.model
        if c.joint_names[7:13] != [
            "right_" + f + "-" + j for f in ("m", "r") for j in ("abd", "mcp", "pip")
        ]:
            raise ValueError("Unexpected finger order")
        # Palm local +Y is its normal. Compensate the slope of the collision hull.
        base = m.body("orient")
        base.quat[:] = _quat_mul(
            np.array([np.cos(0.095), 0.0, np.sin(0.095), 0.0]),
            np.array([0.5, 0.5, -0.5, -0.5]),
        )
        base.pos[2] = 0.20
        mujoco.mj_setConst(m, c.data)
        self.coin = m.geom("coin_geom").id
        self.palm = set(
            np.flatnonzero((m.geom_bodyid == c.palm_body) & (m.geom_contype != 0))
        )
        tip_ids = {
            m.body(n).id
            for n in (c.tip_bodies["middle"], "right_M-FingerTipAssembly_424a8e75")
        }
        self.tips = set(
            np.flatnonzero(
                np.isin(m.geom_bodyid, list(tip_ids)) & (m.geom_contype != 0)
            )
        )
        if len(self.tips) != 2 or not self.palm:
            raise ValueError("Missing palm or fingertip collision hull")
        m.geom_friction[list(self.palm) + [self.coin]] = [palm_mu, 0.0003, 0.0001]
        m.geom_friction[list(self.tips)] = [tip_mu, 0.001, 0.0001]
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        q = np.zeros(c.n_joints)
        _, _, am, ar, _, _, bm, br, _, _, _, span = params
        q[7:13] = [
            am - bm / 2,
            1.66 - span / 2,
            1.69,
            ar - br / 2,
            1.66 + span / 2,
            1.60,
        ]
        c.hold_pose = np.clip(q, c.joint_lower, c.joint_upper)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (self.n_joints * 3 + 22,), np.float32
        )

    def _pose(self):
        c = self.core
        palm = c.data.xmat[c.palm_body].reshape(3, 3)
        rel = palm.T @ c.data.xmat[c.object_body].reshape(3, 3)
        return (
            math.atan2(-rel[0, 0], -rel[2, 0]),
            rel[1, 2],
            palm.T @ (c.object_position() - c.palm_position()),
        )

    def _observation(self):
        phase = 2 * np.pi * self.step_count / self.params[9]
        return np.append(
            super()._observation(),
            [
                np.sin(phase),
                np.cos(phase),
                self.spin_acc / self.success_rad,
                self.supported,
                self.touch,
                self.still / 5.0,
                self.brake_at is not None,
                self.step_count / self.max_steps,
            ],
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        c = self.core
        c.reset_state(c.hold_pose)
        origin = c.palm_position() + np.array([*self.params[:2], 22.0]) * 0.001
        c.place_object(
            origin,
            np.array([1.0, 0.0, 0.0, 0.0]),
            0.0012 * self.jitter,
            0.5 * self.jitter,
            0.06 * self.jitter,
            rng=self.np_random,
        )
        mujoco.mj_step(c.model, c.data, nstep=100)
        mujoco.mj_forward(c.model, c.data)
        self.yaw, _, self.start = self._pose()
        self.step_count = self.still = self.touches = self.air = 0
        self.brake_at = None
        self.spin_acc = 0.0
        self.supported, self.touch = self._contact()
        return self._observation(), dict(self._metrics(), is_success=False, drop=False)

    def _contact(self):
        contacts = self.core.data.contact
        others = {
            int(a if b == self.coin else b)
            for a, b in contacts.geom
            if self.coin == a or self.coin == b
        }
        return bool(others & self.palm), bool(others & self.tips)

    def step(self, action):
        c = self.core
        if not self.action_space.contains(np.asarray(action, dtype=np.float32)):
            raise ValueError("Invalid finger action")
        previous = c.previous_action.copy()
        action = c.apply_action(
            action, c.hold_pose, self.residual_scale, self.max_command_rate_rad
        )
        mujoco.mj_forward(c.model, c.data)
        self.step_count += 1
        yaw, vertical, position = self._pose()
        delta = (yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw = yaw
        distance = float(np.linalg.norm(position - self.start))
        self.supported, self.touch = self._contact()
        self.touches += int(self.touch)
        self.air = 0 if self.supported else self.air + 1
        penetration = c.max_penetration_mm()
        dropped = distance > 0.022 or vertical < 0.80 or self.air >= 3
        failed = dropped or penetration > 2 or abs(delta) > 0.6 or not c.finite()
        # Never erase reverse motion. Airborne phases invalidate sustained support.
        if not failed:
            self.spin_acc += delta
        if -self.spin_acc >= self.success_rad and self.brake_at is None:
            self.brake_at = self.step_count - 1
        velocity = c.object_velocity()
        speed = np.linalg.norm(velocity[3:])
        steady = (
            not failed
            and self.supported
            and speed < 0.5
            and np.linalg.norm(velocity[:3]) < 0.02
            and self.touches >= 5
            and -self.spin_acc >= self.success_rad
        )
        self.still = self.still + 1 if steady else 0
        success = self.still >= 5
        rate = 0.02 * float(np.mean((action - previous) ** 2))
        reward = (
            (-delta if not failed else -5.0)
            - rate
            - 0.002
            - 0.02 * (distance / 0.022) ** 2
        )
        reward += 10.0 * success
        info = dict(
            self._metrics(),
            is_success=success,
            drop=bool(dropped),
            supported=self.supported,
            finger_contact=self.touch,
            drift_mm=distance * 1000,
            collision_failure=penetration > 2,
            arrival_time=self.step_count * c.control_dt if success else None,
            elapsed_time=self.step_count * c.control_dt,
            action_change_penalty=rate,
            reward_components={"spin": -delta if not failed else 0.0, "total": reward},
        )
        terminated = bool(success or failed)
        return (
            self._observation(),
            float(reward),
            terminated,
            self.step_count >= self.max_steps and not terminated,
            info,
        )
