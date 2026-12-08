"""Shared environment logic for the two object-twirl tasks.

The agent controls the same validated 16-DoF finger servo stack around a
constant pre-pinch prior; the object starts lightly pinched between the
thumb and index fingertips. Reward = accumulated net rotation about the
task's body-fixed twirl axis (progress-shaped, shake-resistant), plus hold
and drop terms. Success = |accumulated rotation| >= success_rad.
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .obj_common import ObjectHandCore


class TwirlEnvBase(gym.Env):
    metadata = {"render_modes": []}

    scene_key: str = ""
    spin_axis_local: np.ndarray = None  # set by subclass
    object_offset: np.ndarray = None    # fine-tuning nudge on placement center

    # reward / episode shaping
    success_rad: float = np.pi
    max_episode_seconds: float = 3.0
    spin_step_clamp_rad: float = 0.6
    w_spin: float = 1.0
    w_hold: float = 0.04
    w_drop: float = 5.0
    w_success: float = 10.0
    w_action_rate: float = 0.005
    w_force: float = 0.01
    w_collision: float = 2.0
    w_time: float = 0.01
    drop_palm_margin: float = 0.08
    drop_palm_dist: float = 0.20
    hold_palm_dist: float = 0.10

    start_noise_std_rad: float = 0.02
    pos_jitter: float = 0.0012
    yaw_jitter: float = 0.30
    tilt_jitter: float = 0.06

    def __init__(self, control_dt: float = 0.02, physics_dt: float = 0.002,
                 residual_scale: float = 0.3, max_command_rate_rad: float = 0.15,
                 model_path=None, targets_path=None):
        super().__init__()
        self.core = ObjectHandCore(self.scene_key, model_path=model_path,
                                   targets_path=targets_path,
                                   control_dt=control_dt, physics_dt=physics_dt)
        self.n_joints = self.core.n_joints
        self.max_steps = int(round(self.max_episode_seconds / control_dt))
        self.residual_scale = float(residual_scale)
        self.max_command_rate_rad = float(max_command_rate_rad)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_joints,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.n_joints * 3 + 14,),
                                            dtype=np.float32)
        self.np_random = np.random.default_rng(1101)
        self.step_count = 0
        self.spin_acc = 0.0
        self.spin_axis = np.asarray(self.spin_axis_local, dtype=np.float64)
        self.offset = np.asarray(self.object_offset, dtype=np.float64)

    # -- gym API ----------------------------------------------------------------
    def _observation(self):
        c = self.core
        q = c.data.qpos[c.qpos_ids]
        obj_pos = c.object_position() - c.palm_position()
        quat = c.object_quat()
        vel = c.object_velocity()
        return np.concatenate([
            c.normalized_position(q),
            c.data.qvel[c.qvel_ids] / 10.0,
            c.previous_action,
            obj_pos * 10.0,
            quat,
            np.clip(vel[:3], -1.0, 1.0),
            np.clip(vel[3:], -50.0, 50.0) / 50.0,
            [np.clip(abs(self.spin_acc) / np.pi, 0.0, 4.0)],
        ]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.core.reset_state(self.core.hold_pose, self.start_noise_std_rad, self.np_random)
        nominal = self.core.placement[self.scene_key]
        self.core.place_object(nominal["center"] + self.offset, nominal["quat"],
                               self.pos_jitter, self.yaw_jitter, self.tilt_jitter,
                               rng=self.np_random)
        mujoco.mj_forward(self.core.model, self.core.data)
        self.step_count = 0
        self.spin_acc = 0.0
        info = {"is_success": False, "arrival_time": None, "spin_deg": 0.0, "drop": False}
        info.update(self._metrics())
        return self._observation(), info

    def _metrics(self):
        c = self.core
        return {
            "spin_deg": float(np.degrees(self.spin_acc)),
            "object_height": float(c.object_position()[2]),
            "max_penetration_mm": c.max_penetration_mm(),
        }

    def step(self, action):
        self.core.apply_action(action, self.core.hold_pose,
                               self.residual_scale, self.max_command_rate_rad)
        self.step_count += 1
        finite = self.core.finite()

        obj_pos = self.core.object_position()
        palm_pos = self.core.palm_position()
        palm_dist = float(np.linalg.norm(obj_pos - palm_pos))
        dropped = bool(obj_pos[2] < palm_pos[2] - self.drop_palm_margin
                       or palm_dist > self.drop_palm_dist)
        held = finite and not dropped and palm_dist < self.hold_palm_dist

        spin_rate = 0.0
        if held:
            omega = self.core.object_velocity()[3:]
            spin_rate = float(omega @ self.core.spin_axis_world(self.spin_axis))
        delta = np.clip(spin_rate * self.core.control_dt, -self.spin_step_clamp_rad,
                        self.spin_step_clamp_rad)
        prev_abs = abs(self.spin_acc)
        self.spin_acc += delta
        spin_progress = abs(self.spin_acc) - prev_abs

        penetration = self.core.max_penetration_mm() if finite else 1e6
        collision_failure = penetration > 5.0
        success = bool(abs(self.spin_acc) >= self.success_rad) and finite and not dropped
        arrival_time = self.step_count * self.core.control_dt if success else None

        force_scale = np.max(np.abs(self.core.model.actuator_forcerange[self.core.actuator_ids]), axis=1)
        norm_force = (self.core.data.actuator_force[self.core.actuator_ids] / force_scale
                      if finite else np.full(self.n_joints, 10.0))
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        reward = (self.w_spin * spin_progress
                  + (self.w_hold if held else 0.0)
                  - self.w_action_rate * float(np.mean((action - self.core.previous_action) ** 2))
                  - self.w_force * float(np.mean(norm_force ** 2))
                  - self.w_collision * max(0.0, penetration - 0.5) / 5.0
                  - self.w_time)
        if success:
            reward += self.w_success
        if dropped or not finite:
            reward -= self.w_drop

        terminated = bool(success or dropped or not finite)
        truncated = bool(self.step_count >= self.max_steps and not terminated)
        info = {"is_success": success, "arrival_time": arrival_time,
                "collision_failure": collision_failure, "drop": dropped,
                "spin_deg": float(np.degrees(self.spin_acc)),
                "reward_components": {"spin": self.w_spin * spin_progress,
                                      "total": reward},
                "elapsed_time": self.step_count * self.core.control_dt}
        info.update(self._metrics())
        return self._observation(), reward, terminated, truncated, info
