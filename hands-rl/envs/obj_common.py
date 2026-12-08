"""Object-twirl core for the two in-hand dexterous tasks (coin / chopstick).

Extends HandCore with a freejoint object, geometry-derived placement between
the thumb and index fingertips at a pre-pinch pose, and spin accumulation
about the task's body-fixed twirl axis. Reuses the validated v3 servo recipe
(position actuators kp=12/kv=0.5, implicitfast, residual absolute actions).
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .hand_core import HandCore

_ASSET_ROOT = Path(__file__).resolve().parents[1] / "assets/orca_v2"

SCENES = {
    "coin": _ASSET_ROOT / "scene_coin.xml",
    "stick": _ASSET_ROOT / "scene_stick.xml",
    "cap": _ASSET_ROOT / "scene_cap.xml",
}

_DIR_MIX = 0.60


def _quat_from_z_axis(axis: np.ndarray) -> np.ndarray:
    """Quaternion rotating +z onto the (unit) axis (shortest arc)."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, axis)
    s = np.linalg.norm(v)
    c = float(np.dot(z, axis))
    if s < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]) if c > 0 else np.array([0.0, 1.0, 0.0, 0.0])
    v /= s
    angle = np.arctan2(s, c)
    return np.concatenate([[np.cos(angle / 2.0)], np.sin(angle / 2.0) * v])


def _axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    return np.concatenate([[np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


class ObjectHandCore(HandCore):
    """HandCore plus a freejoint object named `coin` or `stick`."""

    HOLD_MIX = {"coin": 0.30, "stick": 0.30, "cap": 0.30}

    def __init__(self, scene_key: str, **kwargs):
        model_path = kwargs.pop("model_path", None) or str(SCENES[scene_key])
        super().__init__(model_path=model_path, **kwargs)
        self.scene_key = scene_key
        self.object_body = self.model.body(scene_key).id
        self.object_qpos_adr = self.model.joint(f"{scene_key}_joint").qposadr[0]
        self.object_qvel_adr = self.model.joint(f"{scene_key}_joint").dofadr[0]
        self.palm_body = self.model.body("right_R-Carpals_8d1f1041").id
        mix = self.HOLD_MIX[scene_key]
        self.hold_pose = (1.0 - mix) * self.targets["OPEN"] + mix * self.targets["OK"]
        self._derive_placement()

    # -- placement geometry (computed once at init from forward kinematics) ---
    def _tips_at(self, pose: np.ndarray):
        saved = self.data.qpos[self.qpos_ids].copy()
        self.data.qpos[self.qpos_ids] = pose
        mujoco.mj_forward(self.model, self.data)
        tips = {k: self.tip_position(k) for k in ("thumb", "index", "middle")}
        self.data.qpos[self.qpos_ids] = saved
        mujoco.mj_forward(self.model, self.data)
        return tips

    def _body_world(self, name: str):
        bid = self.model.body(name).id
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    def _derive_placement(self):
        saved = self.data.qpos[self.qpos_ids].copy()
        self.data.qpos[self.qpos_ids] = self.hold_pose
        mujoco.mj_forward(self.model, self.data)
        palm_pos, palm_rot = self._body_world("right_R-Carpals_8d1f1041")
        # Both objects rest on the palm-up carpals surface near the finger
        # bases (empirically stable zone); the stick's long axis (+x local)
        # points along the extended fingers, the coin's symmetry axis +z.
        local = self.PALM_LOCAL[self.scene_key]  # [out of palm, across, toward fingers]
        center = palm_pos + palm_rot @ local
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.qpos[self.qpos_ids] = saved
        mujoco.mj_forward(self.model, self.data)
        self.placement = {self.scene_key: {"center": center, "quat": quat}}

    PALM_LOCAL = {
        "coin": np.array([0.016, 0.0, 0.028]),
        "stick": np.array([0.015, 0.002, 0.037]),
        "cap": np.array([0.014, 0.0, 0.032]),
    }

    # -- object state -----------------------------------------------------------
    def object_position(self) -> np.ndarray:
        return self.data.qpos[self.object_qpos_adr:self.object_qpos_adr + 3].copy()

    def object_quat(self) -> np.ndarray:
        return self.data.qpos[self.object_qpos_adr + 3:self.object_qpos_adr + 7].copy()

    def object_velocity(self) -> np.ndarray:
        return self.data.qvel[self.object_qvel_adr:self.object_qvel_adr + 6].copy()

    def palm_position(self) -> np.ndarray:
        return self.data.xpos[self.palm_body].copy()

    def spin_axis_world(self, axis_local: np.ndarray) -> np.ndarray:
        quat = self.object_quat()
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        return rot.reshape(3, 3) @ axis_local

    def place_object(self, center: np.ndarray, quat: np.ndarray, pos_jitter=0.0,
                     yaw_jitter=0.0, tilt_jitter=0.0, rng=None):
        center = np.asarray(center, dtype=np.float64).copy()
        quat = np.asarray(quat, dtype=np.float64).copy()
        if pos_jitter and rng is not None:
            center += rng.normal(0.0, pos_jitter, 3)
        if (yaw_jitter or tilt_jitter) and rng is not None:
            axis = self.spin_axis_world_for(quat, np.array([0.0, 0.0, 1.0]))
            quat = _quat_mul(_axis_angle_quat(axis, rng.uniform(-yaw_jitter, yaw_jitter)), quat)
            rnd_axis = rng.normal(size=3)
            rnd_axis /= np.linalg.norm(rnd_axis)
            quat = _quat_mul(_axis_angle_quat(rnd_axis, rng.uniform(0.0, tilt_jitter)), quat)
        self.data.qpos[self.object_qpos_adr:self.object_qpos_adr + 3] = center
        self.data.qpos[self.object_qpos_adr + 3:self.object_qpos_adr + 7] = quat / np.linalg.norm(quat)
        self.data.qvel[self.object_qvel_adr:self.object_qvel_adr + 6] = 0.0

    @staticmethod
    def spin_axis_world_for(quat: np.ndarray, axis_local: np.ndarray) -> np.ndarray:
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        return rot.reshape(3, 3) @ axis_local
